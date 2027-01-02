# 接入、相机标定与输出字段

[首页](../README.md) · [处理流程](algorithm.md) · [验证方法](validation.md)

## 1　先把视频跑起来

在仓库根目录运行 `bash run.sh` 会编译演示，读取随附样片，并生成 `out/demo.mp4` 和 `out/events.jsonl`。输出文件已存在时将被覆盖，请对要保留的运行使用不同名字。下面的命令直接调用编译好的程序。

```bash
./build/armor_demo --input samples/spin.mp4 --camera samples/camera.json \
  --device CPU --lead-ms 100 --output out/view.mp4 --jsonl out/view.jsonl
```

| 选项 | 默认值和行为 |
| --- | --- |
| `--input FILE` | `samples/spin.mp4`。本地视频文件，必须有严格递增的时间戳 |
| `--camera FILE` | `samples/camera.json`。整个视频使用同一个机位 |
| `--model FILE` | [仓库内的模型](../models/README.md)。只接受本项目的静态输入和双输出格式 |
| `--device CPU` 或 `--device GPU` | 默认 CPU，全精度推理。GPU 请求使用模型精度，设备不可用时会报告错误，不自动切换设备 |
| `--start S` | 默认从头读。跳过时间小于 S 秒的帧，首次处理的帧从空轨迹开始，保留原始帧号和时间 |
| `--frames N` | 最多处理 N 帧。0 或省略时处理至片尾 |
| `--lead-ms N` | 正整数毫秒，默认 100。可用 1000、1500、2000 等。视频剩余时长不足时仍会输出未来位姿，但没有到期画面可比较 |
| `--show` | 桌面窗口按输入时间回放，按 Q 或 Esc 退出。处理跟不上时播放会变慢 |
| `--output FILE.mp4` | 写出 1280 × 1000 的叠加视频，OpenCV 的 `mp4v` 编码，帧率取输入标称值 |
| `--jsonl FILE` | 输出逐帧 JSON。未指定输出或显示选项时只打印统计 |

[视频读取器](../app/video.cpp)通过 FFmpeg 取得每帧的展示时间戳，相对第一帧的时刻以秒计。单帧处理耗时与预测时间基准分离。输入可变帧率时，跟踪间隔取自时间戳，导出视频按固定帧率写入，分析间隔应以日志为准。离线回放无需实时完成。实时系统应使用相机曝光时间，不能把处理完一帧的时间当作曝光时刻。

## 2　怎样换相机

复制 [camera.json](../samples/camera.json) 到自己的配置文件，并用 `--camera` 传入。示例数值只用于演示拍摄组。配置文件是标准 JSON，所有下表字段都应提供。

| 字段 | 定义与单位 |
| --- | --- |
| `width`、`height` | 标定时图像宽高，像素 |
| `K` | 逐行展开的 `[fx,0,cx,0,fy,cy,0,0,1]`，单位为像素 |
| `dist` | OpenCV 针孔模型畸变系数，接受 0、4、5、8、12、14 项。常用前五项为 `[k1,k2,p1,p2,k3]` |
| `pitch_x_mm`、`pitch_y_mm` | 发光灯排两轴的实际相邻灯距，毫米。此处的 pitch 指间距 |
| `sigma_px` | 原标定分辨率下点位的像素噪声标准差，参与点集跨度、离群剔除和观测权重计算 |
| `tilt_deg` | 普通车板面外法线相对水平面的仰角，向上为正，默认示例为 15° |
| `pitch_down_deg` | 固定相机光轴相对水平面的下俯角，度，向下为正 |
| `roll_deg` | 相机滚转角，度。旋转矩阵的约定见 [record.hpp](../app/record.hpp) |
| `twc_m` | 世界坐标中的相机光心位置，米 |

相机无旋转时，图像向右对应世界 +X，图像向下对应世界 −Z，镜头朝向世界 +Y。演示设相机水平方位为零。程序只对**视野、裁切和宽高比均一致**的缩放做自动换算。宽高比不一致会退出，等比例裁切造成的视场变化无法通过宽高比判断。比例 s 为输入宽度除以标定宽度。焦距和 `sigma_px` 乘 s，主点使用 `(c + 0.5) × s - 0.5`。先裁切、补边或去畸变的输入应配套更新内参，已去畸变时传修正后的内参和空畸变数组。

实物接入建议依次检查以下项目。

1. 在实际分辨率和焦距下标定并检查边缘重投影。不要把毫米焦距直接填到 `fx`。
2. 实测灯距和安装角。其他量不变时，灯距大约偏大 1%，估计距离也会大约偏大 1%，在 5 米处就约差 5 厘米。
3. 让相机保持静止，检查正面和侧面的板面法线、尺度及点号。若要从发光框中心换算到其他机械基准点，需要实测两者在板坐标系中的偏移。
4. 用固定目标转动相机，验证相机到世界的变换及时间同步。世界坐标中的静止板应基本不动。若随着镜头转动而移动，先检查外参方向、相机光心相对旋转轴的位移和曝光时间。

### 坐标换算

| 数据 | 坐标轴与单位 |
| --- | --- |
| 图像点 | 原图像素，向右、向下。画面缩放仅用于显示 |
| `Pose::rvec`、`t_mm` | 板坐标到相机坐标的旋转向量及发光框中心，弧度、毫米。相机右、下、前 |
| `Pose::normal` | 相机坐标下板面朝外的单位向量 |
| `View::Rwc`、`twc` | 相机到世界的旋转矩阵和光心坐标。世界右、前、上，米 |
| `Estimate`、`Plate` | 世界坐标，米、秒、弧度。水平角零指向世界 −Y，正向转向 +X |

```cpp
cv::Vec3d center_world_m = view.Rwc * (pose.t_mm * 0.001) + view.twc;
cv::Vec3d normal_world = view.Rwc * pose.normal;
cv::Vec3d point_camera_m = view.Rwc.t() * (point_world_m - view.twc);
view.camera.up_cv = view.Rwc.t() * cv::Vec3d(0, 0, 1);
```

移动相机时每帧提供曝光时刻的 `Rwc` 和 `twc`。用姿态传感器时，先做机体到相机的外参变换和时间对齐。单独调用 `armor::solve` 时若完全没有可靠的重力方向，可让 `up_cv` 为空。整车估计仍需要可信的世界坐标变换。`Plate::right()`、`down()`、`normal()` 均在世界系。构造右手旋转矩阵时，三列依次取向右、向下、**负外法线**。

## 3　嵌入其他 C++ 工程

把本仓库放到上层工程的 `RM2027-Armor/` 子目录。在上层 `CMakeLists.txt` 链接静态库即可。作为子目录时默认关闭演示和本仓库测试，库本身只依赖 C++17、OpenVINO Runtime、OpenCV 4 的 core、imgproc、calib3d 和 Eigen 3.3 以上。FFmpeg、nlohmann_json、窗口与视频读写由演示程序使用。

```cmake
cmake_minimum_required(VERSION 3.16)
project(MyVision LANGUAGES CXX)
add_subdirectory(RM2027-Armor)
add_executable(my_vision main.cpp)
target_link_libraries(my_vision PRIVATE armor10::armor10)
```

下面的类接受调用方提供的原始帧及标定，跟踪蓝方 3 号。将类放在自己的 `main.cpp` 或头文件里。模型路径由调用方传入，按工作目录解析。实例应在主循环之外创建一次。示例每次提交后立即取回，以便清楚展示各个数据的归属。

```cpp
#include <motion/tracker.hpp>
#include <vision/pipeline.hpp>
#include <stdexcept>

class BlueThree {
    armor::Detector detector_;
    armor::motion::Tracker track_;

    static armor::motion::Config tracking() {
        armor::motion::Config c;
        c.target = armor::TargetClass::Robot3;
        c.color = 1;
        return c;
    }

  public:
    explicit BlueThree(const std::string &model)
        : detector_(armor::Config{model, "CPU", 2, {}}), track_(tracking()) {}

    std::optional<armor::motion::Estimate> process(
        uint64_t id, const cv::Mat &bgr, armor::motion::View view) {
        view.camera.up_cv = view.Rwc.t() * cv::Vec3d(0, 0, 1);
        detector_.submit(id, bgr);
        auto raw = detector_.receive();
        if (raw.id != id)
            throw std::logic_error("unexpected frame");
        auto plates = armor::locate(raw, bgr, view.camera);
        auto status = track_.step(view, plates);
        if (!status.confirmed)
            return std::nullopt;
        return track_.forecast(0.100);
    }
};
```

`view.t` 必须为单调递增的曝光时刻，单位秒。`view.camera` 按原始帧的实际分辨率配置。若修改板面仰角，还要让 `motion::Config::vehicle_tilt` 与 `camera.tilt_deg` 一致，前者单位为弧度。要输出其他时距，可在同一帧多次查询 `forecast`。如果曝光到当前经过了 15 毫秒，又想看当前起 100 毫秒后的结果，应查询 `0.115` 秒。

**提高吞吐量**时参照 [main.cpp](../app/main.cpp) 与 [session.cpp](../app/session.cpp)。一个调用线程维护一个检测器和最多两个在途请求，先提交，再按先进先出接收。`submit` 已把像素缩放到请求内存，但 `locate` 还要读原始图。保存每个帧号对应的原图、曝光时刻、外参，禁止采集线程提前复用这块缓冲。`receive` 可阻塞，`ready` 可检查队首是否完成，片尾需取完所有在途结果。禁止按完成先后乱序推进跟踪。多车只需做一次全图检测和精修，然后把同一份 `Processed` 送入各自的跟踪器。即使这一帧没有检测，也要对已有实例调用 `step`。

### 查询不同预测时距

每次更新后可按任意顺序查询同一条轨迹。接口用秒，命令行用毫秒。以下示例查询最近一次曝光后 1.5 秒，即命令行的 `--lead-ms 1500`。

```cpp
auto state = tracker.step(view, processed);
if (state.confirmed) {
    if (auto future = tracker.forecast(1.5)) {
        // future->t 等于 view.t + 1.5，future->plates 包含所有板面。
    }
}
```

预测时距与容许漏检的时长独立。例如最近一次有效观测在 10.00 秒，10.10 秒收到空帧并调用了 `step`，这时 `forecast(1.5)` 查询的是 11.60 秒。跟踪器会自行计入 0.10 秒的观测空窗。默认空窗超过 0.24 秒时，即使查询更远的时刻也不会得到结果。无需为长时预测增加 `max_coast`。

### 观察轨迹的可靠性

- `initialized` 表示有初值。`forecast` 对尚未确认的轨迹也可能返回候选，使用时应先看 `confirmed`。未初始化或当前观测过期时返回空值。`forecast` 和 `forecast_candidates` 均接受非负有限秒数，传入负值、无穷大或非数会抛出 `std::invalid_argument`，预测时刻或状态计算溢出会抛出 `std::overflow_error`。
- `sources[i]` 是本帧第 i 面对应的输入检测下标，−1 表示没有匹配。`Plate::seen` 表示这面在轨迹历史中出现过。`age` 表示距离上次成功更新的秒数。`generation` 改变后丢弃上代板号绑定。
- 车辆的 `height_resolved` 表示见过相邻面。前哨站需有几何信息并且首选高度解释的相对权重大于 0.98。低置信时不应只使用一个板高假设。
- `Status::recent` 按三个固定时距记录近期可比较点的平滑像素误差。它统计已发生的差异。演示的 `arrival` 单独保存当时选中的一块未来板，两者统计方式不同。

### 外部输入前哨站和基地

[Measurement](../src/motion/tracker.hpp) 需要 `target`、`color`、`score` 和固定顺序的 `points`。传入 `poses = std::nullopt` 允许按当前相机和目标参数补算单板位姿。显式空向量表示此前求解已失败。若提供现成候选，确保点号、单位、相机和安装角一致。这里不能把数字编号强制转换为枚举值。

```cpp
// 初始化一次。示例为红方，对两个目标分别使用对应的外部输入。
armor::motion::Config c;
c.target = armor::TargetClass::Outpost;
c.color = 0;
armor::motion::Tracker outpost(c);
armor::motion::BaseConfig b;
b.color = 0;
armor::motion::BaseTracker base(b);  // 另需 #include <motion/base/base.hpp>

// 每帧。两个输入均为 std::vector<armor::motion::Measurement>。
auto s = outpost.step(view, outpost_observations);
if (s.confirmed) {
    auto candidates = outpost.forecast_candidates(0.1);
    // 检查 s.height_resolved、各候选的 weight 和 estimate。
}
auto stationary = base.step(view, base_observations);
// 对每块静止板检查 confirmed、ambiguous、source、age。
```

如果只知道前哨站平均板高的可信区间，可以使用 [RangedOutpost](../src/motion/height_range.hpp)。它在查询时筛选同一跟踪器的板高候选，不会把区间写回滤波器。仅由区间排除其他高度的结果放在 `provisional`，与多板观测结论冲突时报告 `Conflict`。

同一曝光的所有基地板一起传入。基地没有速度项，`BasePlate::center` 和 `Rwb` 就是该板静止假设下的位置及姿态。安装角未知时可把 `BaseConfig::tilt` 设为 `std::nullopt`。没有可靠分类来源时请不要把车辆强行映射为前哨或基地。

## 4　逐帧日志

[序列化实现](../app/record.hpp)。每行一个 JSON 对象，所有下标从 0 开始。用 `python3 -m json.tool` 查看某帧可以这样做。

```bash
sed -n '70p' out/events.jsonl | python3 -m json.tool
```

| 字段位置 | 含义 |
| --- | --- |
| 根对象 | `frame` 原片帧号，`t_s` 相对首帧时间，`lead_ms` 预测时距。`rejected` 与 `skipped` 分别表示被拒绝和跳过的候选数 |
| `detections[]` | `color` 为 0 红、1 蓝。`number` 为复核后的物理编号。`score` 为目标得分，`box_xywh` 为原图左上角和宽高 |
| `head_number`、`head_number_probs`、`color_probs` | 编号头原始选择，按 1、3、4、7 和红、蓝排列的两组概率 |
| `raw`、`refined` | 各有十个 `[x,y,confidence]`。`aligned` 与 `retried` 表示是否使用了局部修正与重试结果 |
| `poses[]` | 单板候选，可能为空。`ids` 为所用点号，`t_mm`、`rvec`、`normal` 为相机系结果，`rms_px` 为重投影均方根误差，`score` 为代价，较小更优 |
| `tracks[]` | 编号和颜色标识、代次、成功更新数、是否确认、观测年龄、板高是否可区分、每面来源和匹配点数。不同帧轨迹排序会变化 |
| `now`、`future` | 当前和未来的 `t_s`、`center_m`、`velocity_m_s`、`yaw_rad`、`omega_rad_s`、`plates[]`。确认前可为空 |
| `plates[i]` | 第 i 面的世界板心、水平角、仰角、外法向及 `seen` |
| `nearest` | `future.plates` 中离当前相机光心最近的下标，可为空。这个下标与 `detections` 下标不同 |
| `arrival` | 到期的旧预测，包括来源帧 `from_frame`、发出和目标时刻、当时选中的 `slot` 和本次 `rms_px`。时间或同板匹配失败时可能没有可比结果 |

## 5　常见问题

- **找不到 OpenVINO**。确认已装 C++ 头文件、CMake 配置、ONNX 读取组件和设备插件。可运行 `cmake -S . -B build -DOpenVINO_DIR=/usr/lib/cmake/openvino2026.3.0 -DCMAKE_BUILD_TYPE=Release`，目录须替换为实际含 `OpenVINOConfig.cmake` 的路径。检查编译器和 OpenCV 的 C++ 二进制接口是否一致。仅安装 Python 包不能保证能与系统 C++ 库链接。
- **GPU 加载失败**。程序显式请求设备，没有隐式 CPU 回退。检查设备插件、驱动和权限，先用 `--device CPU` 检查模型和输入。历史 AMD 机器依赖特定运行时与驱动组合，详见[性能边界](validation.md)。
- **无桌面或视频编码器**。不要传 `--show`。若 OpenCV 没有可用的 MPEG-4 编码器，可只传 `--jsonl out/events.jsonl` 执行完整计算，或安装带视频写出后端的 OpenCV。
- **有框但无预测**。先看 `poses` 是否为空、点号和分布是否合理，再看 `confirmed`、`sources` 和 `age_s`。持续出现大量残差或板心跳变时检查时间单位、内参是否与原图对应、重力方向、灯距和目标几何。
- **只需静态库**。独立配置时传 `-DARMOR_DEMO=OFF -DBUILD_TESTING=OFF`。编译资源有限可设置 `CMAKE_BUILD_PARALLEL_LEVEL=1 bash run.sh`。
