#include "armor.hpp"
#include <chrono>
#include <openvino/core/preprocess/pre_post_process.hpp>
#include <openvino/openvino.hpp>
#include <stdexcept>

namespace armor {
using Clock = std::chrono::steady_clock;
static double elapsed(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

struct Detector::Impl {
    struct Slot {
        ov::InferRequest request;
        Transform xf;
        uint64_t id = 0;
        double pre_ms = 0;
    };
    Config cfg;
    Device device;
    ov::Core core;
    ov::CompiledModel compiled;
    std::vector<Slot> ring;
    int first = 0, count = 0;
    std::array<int, 2> index{{-1, -1}};
    explicit Impl(Config params) : cfg(std::move(params)) {
        if (cfg.requests < 1 || cfg.requests > 16)
            throw std::invalid_argument("requests must be 1..16");
        if (cfg.device != "CPU" && cfg.device != "GPU")
            throw std::invalid_argument("expected CPU or GPU");
        device.name = core.get_property(cfg.device, ov::device::full_name);
        device.architecture = core.get_property(cfg.device, ov::device::architecture);
        device.version = ov::get_openvino_version().buildNumber;
        auto model = core.read_model(cfg.model);
        auto shape = model->input().get_shape();
        if (shape.size() != 4 || shape[0] != 1 || shape[1] != 3 || shape[2] != 864 ||
            shape[3] != 1024 || model->outputs().size() != 2)
            throw std::invalid_argument("expected 1x3x864x1024 static DualPose model");
        device.net = {int(shape[3]), int(shape[2])};
        auto type = model->input().get_element_type();
        if (type != ov::element::f16 && type != ov::element::f32)
            throw std::invalid_argument("unsupported precision");
        ov::preprocess::PrePostProcessor pp(model);
        pp.input()
            .tensor()
            .set_element_type(ov::element::u8)
            .set_layout("NHWC")
            .set_color_format(ov::preprocess::ColorFormat::BGR);
        pp.input()
            .preprocess()
            .convert_element_type(ov::element::f32)
            .convert_color(ov::preprocess::ColorFormat::RGB)
            .scale({255.f, 255.f, 255.f});
        pp.input().model().set_layout("NCHW");
        for (int i = 0; i < 2; i++)
            pp.output(i).tensor().set_element_type(ov::element::f32);
        // No AUTO, HETERO, batch variants or CPU fallback. Every request uses this one compiled model.
        ov::AnyMap settings{
            ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY),
            ov::hint::inference_precision(cfg.device == "CPU" ? ov::element::f32 : type),
            ov::num_streams(1)};
        compiled = core.compile_model(pp.build(), cfg.device, settings);
        device.execution_devices = compiled.get_property(ov::execution_devices);
        if (device.execution_devices.empty())
            throw std::runtime_error("missing execution device");
        for (const auto &dev : device.execution_devices)
            if (dev.rfind(cfg.device, 0) != 0)
                throw std::runtime_error("unexpected device: " + dev);
        device.precision = compiled.get_property(ov::hint::inference_precision).get_type_name();
        device.streams = compiled.get_property(ov::num_streams);
        for (int i = 0; i < 2; i++) {
            auto s = compiled.output(i).get_shape();
            for (int l = 0; l < 2; l++) {
                size_t stride = 8u << l;
                if (s == ov::Shape{1, kChannels, shape[2] / stride, shape[3] / stride})
                    index[l] = i;
            }
        }
        if (index[0] < 0 || index[1] < 0)
            throw std::runtime_error("raw head shape mismatch");
        ring.resize(cfg.requests);
        for (auto &slot : ring)
            slot.request = compiled.create_infer_request();
    }
};
Detector::Detector(const Config &cfg) : impl_(std::make_unique<Impl>(cfg)) {
}
Detector::~Detector() = default;
const Device &Detector::device() const {
    return impl_->device;
}
int Detector::pending() const {
    return impl_->count;
}
void Detector::submit(uint64_t id, const cv::Mat &bgr) {
    auto t = Clock::now();
    auto &a = *impl_;
    if (a.count == a.cfg.requests)
        throw std::logic_error("receive before submitting to a full detector");
    auto &r = a.ring[(a.first + a.count) % a.cfg.requests];
    r.id = id;
    auto tensor = r.request.get_input_tensor();
    cv::Mat input(a.device.net, CV_8UC3, tensor.data<uint8_t>());
    r.xf = Transform::fit(bgr.size(), a.device.net);
    r.xf.render(bgr, input);
    r.pre_ms = elapsed(t);
    r.request.start_async();
    ++a.count;
}
bool Detector::ready() {
    return pending() && impl_->ring[impl_->first].request.wait_for(std::chrono::milliseconds(0));
}
Result Detector::receive() {
    auto &a = *impl_;
    if (!a.count)
        throw std::logic_error("receive without submission");
    auto &r = a.ring[a.first];
    r.request.wait();
    auto start = Clock::now();
    std::array<Plane, 2> planes;
    std::array<ov::Tensor, 2> outputs;
    for (int l = 0; l < 2; l++) {
        int s = 8 << l;
        outputs[l] = r.request.get_output_tensor(a.index[l]);
        if (!outputs[l].is_continuous())
            throw std::runtime_error("raw heads must be contiguous");
        planes[l] = {outputs[l].data<float>(), a.device.net.width / s, a.device.net.height / s, s};
    }
    Result result;
    result.id = r.id;
    result.preprocess_ms = r.pre_ms;
    result.detections = decode(planes, r.xf, a.cfg.decode);
    result.decode_ms = elapsed(start);
    a.first = (a.first + 1) % a.cfg.requests;
    --a.count;
    return result;
}
} // namespace armor
