#include "record.hpp"
#include "session.hpp"
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <opencv2/highgui.hpp>
#include <opencv2/videoio.hpp>
#include <stdexcept>

namespace demo {
namespace fs = std::filesystem;
struct Options {
    std::string input = "samples/spin.mp4";
    std::string model = "models/armor10_n_neighbors75_1024x864_fp16.onnx";
    std::string camera_file = "samples/camera.json", device = "CPU";
    std::string output, jsonl;
    int lead_ms = 100, frames = 0;
    double start = 0;
    bool show = false;
};
void help() {
    std::cout << R"(armor_demo  [--input VIDEO] [--camera JSON] [--model ONNX] [--device CPU|GPU]
            [--output VIDEO.mp4] [--jsonl FILE] [--show] [--lead-ms MILLISECONDS]
            [--start SECONDS] [--frames COUNT]
Run from the project root. Defaults to the included short clip, CPU, 100 ms.
Use a positive integer for --lead-ms, e.g. 1000 for one second.
Beyond 500 ms the vehicle continues the fitted trend and periodic motion.
With no output option only statistics are printed. Press Q or Esc to close the viewer.
The bundled fixed-camera calibration is approximate. Supply your own for other footage.
)";
}
Options parse(int argc, char **argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        std::string key = argv[i];
        if (key == "--show") {
            o.show = true;
            continue;
        }
        if (++i == argc)
            throw std::invalid_argument("missing value for " + key);
        std::string value = argv[i];
        auto number = [&](bool integer) {
            size_t n = 0;
            double v = std::stod(value, &n);
            if (n != value.size() || !std::isfinite(v) || v < 0 || v > 1e9 ||
                (integer && std::floor(v) != v))
                throw std::invalid_argument("invalid " + key);
            return v;
        };
        if (key == "--input")
            o.input = value;
        else if (key == "--camera")
            o.camera_file = value;
        else if (key == "--model")
            o.model = value;
        else if (key == "--device")
            o.device = value;
        else if (key == "--output")
            o.output = value;
        else if (key == "--jsonl")
            o.jsonl = value;
        else if (key == "--start")
            o.start = number(false);
        else if (key == "--frames")
            o.frames = int(number(true));
        else if (key == "--lead-ms")
            o.lead_ms = int(number(true));
        else
            throw std::invalid_argument("unknown option " + key);
    }
    if (o.lead_ms < 1)
        throw std::invalid_argument("--lead-ms must be a positive integer");
    if (o.device != "CPU" && o.device != "GPU")
        throw std::invalid_argument("device must be CPU or GPU");
    if (o.input == "samples/spin.mp4" && !fs::is_regular_file(o.input))
        throw std::invalid_argument("missing samples/spin.mp4; use --input VIDEO or run "
                                    "bash tools/make_sample.sh ORIGINAL.mp4 (see samples/README.md)");
    std::vector<fs::path> inputs{o.input, o.model, o.camera_file};
    for (const auto &p : inputs) {
        if (!fs::is_regular_file(p))
            throw std::invalid_argument("missing file " + p.string());
    }
    for (const auto &out : {o.output, o.jsonl}) {
        if (out.empty())
            continue;
        auto path = fs::weakly_canonical(fs::absolute(out));
        for (const auto &p : inputs)
            if (path == fs::weakly_canonical(fs::absolute(p)) ||
                (fs::exists(out) && fs::exists(p) && fs::equivalent(out, p)))
                throw std::invalid_argument("output aliases an input or another output");
        inputs.push_back(out);
        if (path.has_parent_path())
            fs::create_directories(path.parent_path());
    }
    return o;
}

struct Stats {
    int frames = 0, detected = 0, solved = 0, confirmed = 0, matched = 0, detections = 0;
    std::vector<double> errors;
    void add(const Report &r) {
        ++frames;
        detected += !r.data.plates.empty();
        detections += int(r.data.plates.size());
        solved += std::any_of(r.data.plates.begin(), r.data.plates.end(),
                              [](auto &p) { return !p.poses.empty(); });
        bool predicted = false, observed = false;
        for (auto &t : r.tracks) {
            predicted |= t.issued.has_value();
            observed |= t.issued && t.status.matched > 0;
            if (t.error_px)
                errors.push_back(*t.error_px);
        }
        confirmed += predicted;
        matched += observed;
    }
    void print() {
        std::cout << "frames=" << frames << " with_detections=" << detected << " with_poses=" << solved
                  << " detections=" << detections << " with_forecast=" << confirmed
                  << " matched_forecast=" << matched << " comparisons=" << errors.size();
        if (!errors.empty()) {
            std::sort(errors.begin(), errors.end());
            auto q = [&](double p) { return errors[size_t(std::ceil(p * errors.size())) - 1]; };
            std::cout << " arrival_rms_px_p50=" << q(.5) << " p90=" << q(.9);
        }
        std::cout << '\n';
    }
};

int run(const Options &o) {
    cv::setNumThreads(1);
    Video video(o.input);
    const double fps = video.nominal_fps();
    if (!(fps > 0 && std::isfinite(fps)))
        throw std::runtime_error("missing video rate");
    Frame frame;
    if (!video.next(frame, o.start))
        throw std::runtime_error("no frames at requested start");
    const auto size = frame.bgr.size();
    const auto view = camera(o.camera_file, size);
    std::cout << size.width << "x" << size.height << " nominal_fps=" << fps
              << "  camera=" << o.camera_file << " (fixed camera)\n";
    armor::Config config;
    config.model = o.model;
    config.device = o.device;
    armor::Detector detector(config);
    const auto &info = detector.device();
    std::cout << "OpenVINO " << info.version << "  " << info.name << "  "
              << info.execution_devices.at(0) << "  " << info.precision << '\n';

    Session session(o.lead_ms, fps);
    Stats stats;
    std::ofstream log;
    if (!o.jsonl.empty()) {
        log.exceptions(std::ios::badbit | std::ios::failbit);
        log.open(o.jsonl);
    }
    cv::VideoWriter writer;
    if (o.show)
        cv::namedWindow("Armor 10", cv::WINDOW_NORMAL | cv::WINDOW_KEEPRATIO);
    std::deque<Frame> pending;
    bool stop = false;
    using Clock = std::chrono::steady_clock;
    Clock::time_point first_display;
    const double first_t = frame.t;
    auto finish = [&] {
        const auto raw = detector.receive();
        const auto &f = pending.front();
        auto report = session.step(f, view, raw);
        stats.add(report);
        if (log.is_open())
            log << record(report).dump() << '\n';
        if (o.show || !o.output.empty()) {
            const auto canvas = draw(f, report);
            if (!o.output.empty()) {
                if (!writer.isOpened() &&
                    !writer.open(o.output, cv::VideoWriter::fourcc('m', 'p', '4', 'v'), fps,
                                 canvas.size()))
                    throw std::runtime_error("cannot create output video " + o.output);
                writer.write(canvas);
            }
            if (o.show) {
                cv::imshow("Armor 10", canvas);
                if (stats.frames == 1)
                    first_display = Clock::now();
                double elapsed = std::chrono::duration<double>(Clock::now() - first_display).count();
                double wait = (f.t - first_t + 1. / fps - elapsed) * 1000.;
                int key = cv::waitKey(cvRound(std::clamp(wait, 1., 1000.)));
                stop = key == 27 || key == 'q' || key == 'Q';
            }
        }
        pending.pop_front();
    };
    do {
        if (frame.bgr.size() != size)
            throw std::runtime_error("video resolution changed");
        pending.push_back(std::move(frame));
        const auto &f = pending.back();
        detector.submit(f.id, f.bgr);
        if (detector.pending() == config.requests || detector.ready())
            finish();
        if (stop || (o.frames && stats.frames + detector.pending() >= o.frames))
            break;
    } while (video.next(frame));
    while (detector.pending()) {
        if (stop)
            detector.receive();
        else
            finish();
    }
    writer.release();
    if (log.is_open())
        log.close();
    if (o.show)
        cv::destroyAllWindows();
    stats.print();
    return 0;
}
} // namespace demo

int main(int argc, char **argv) try {
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--help" || std::string(argv[i]) == "-h") {
            demo::help();
            return 0;
        }
    return demo::run(demo::parse(argc, argv));
} catch (const std::exception &e) {
    std::cerr << "armor_demo: " << e.what() << '\n';
    return 1;
}
