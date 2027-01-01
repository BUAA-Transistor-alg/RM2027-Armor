# RM2027-Armor · 十点装甲板识别与整车预测

从一张完整彩色画面中找出 RoboMaster 2027 全边框装甲板，估计每块板的位置和朝向，再把连续帧中看到的不同板面合成同一辆车，给出车体中心、旋转速度和未来 **0 至 500 毫秒**的各板位姿。

仓库只保留一条实测选定的处理流程。C++17 源码、整图检测权重、局部精修与运动预测参数、演示程序和测试均在这里。系统依赖装好后可离线运行，无需下载模型、打开其他工程或提供逐帧标注。

[运行演示](#运行演示) · [样片与原片](samples/README.md) · [算法详解](docs/algorithm.md) · [接入与输出](docs/integration.md) · [验证与局限](docs/validation.md) · [参考与致谢](#参考与致谢)

## 实拍演示

**[▶ 在哔哩哔哩观看十点定位、整车跟踪与 100 毫秒预测](https://www.bilibili.com/video/BV1BY22zFEZU/)**

<details>
<summary>展开内嵌播放器（GitHub 请使用上方链接）</summary>

<iframe src="//player.bilibili.com/player.html?isOutside=true&aid=117877290111144&bvid=BV1BY22zFEZU&cid=44951208180&p=1" title="RoboMaster 2027 十点装甲板识别与整车预测实拍演示" width="100%" height="450" loading="lazy" scrolling="no" border="0" frameborder="no" framespacing="0" allowfullscreen="true"></iframe>

</details>

早期实拍演示使用 AVG 检测模型。本仓库使用 Neighbors75 模型，更新了遮挡处理和局部精修。两者采用同一套整车预测方法，逐帧检测结果可能有差异。

> **演示输入经过重度有损压缩。** 完整包内的 `samples/spin.mp4` 只有约 103 KiB，保留 6 秒全画面。降帧和压缩均会影响定位。要看完整效果，请从 [RoboMaster 官方原视频来源](https://bbs.robomaster.com/wiki/20204847/2320889?source=7) 取得原片并用 `--input` 指定。[截取位置、重制步骤与素材授权说明](samples/README.md)也适用于不带视频的源码包。

![第 69 帧的实际回放，右侧为最近面预测，下方对照三帧前的结果](docs/preview.webp)

*默认演示的第 69 帧。主画面橙框是新预测，中下窗橙圈是第 66 帧发出的预测。*

## 运行演示

推荐 Linux x86-64，使用支持 C++17 的编译器和 CMake 3.16 以上版本。以下步骤在 Ubuntu 22.04、GCC 11、OpenCV 4.5.4 和 OpenVINO 2026.3 的中央处理器上验证过。

1. 安装构建工具、OpenCV、Eigen、JSON 库以及 FFmpeg 开发库。Python 3.8 以上仅用于完整回放测试，`ffmpeg` 命令用于重制样片。

```bash
sudo apt update
sudo apt install build-essential cmake pkg-config libopencv-dev libeigen3-dev \
  nlohmann-json3-dev libavformat-dev libavcodec-dev libavutil-dev libswscale-dev \
  python3 ffmpeg
```

2. 按 [OpenVINO 安装文档](https://docs.openvino.ai/) 安装 **C++ Runtime 开发文件、ONNX 模型读取组件及所需设备插件**。需要能找到 `OpenVINOConfig.cmake`。如已配置 Intel 对应版本的软件源，下面是验证环境中的包名。使用其他版本时请保持各组件版本一致。

```bash
sudo apt install libopenvino-dev-2026.3.0 libopenvino-onnx-frontend-2026.3.0 \
  libopenvino-intel-cpu-plugin-2026.3.0
```

3. 在仓库根目录执行。无图形桌面也可生成视频和逐帧记录。

```bash
bash run.sh
```

打开 **`out/demo.mp4`** 看原画叠加效果。**`out/events.jsonl`** 每帧一行，包含原始与精修十点、候选位姿、跟踪状态、各板预测以及历史预测到期后的对照结果。脚本默认使用 CPU 和 100 毫秒预测时距。若拿到无视频源码包，请先[自行生成样片](samples/README.md)或传入原视频。

```bash
# 实时显示，按 Q 或 Esc 退出
./build/armor_demo --show

# 更换预测时距。无输出参数时只在终端打印统计
./build/armor_demo --lead-ms 250

# 原片或同机位视频。不同机位请再用 --camera 指定实测标定
./build/armor_demo --input /path/to/1.mp4 --start 8.45 --frames 90 --output out/original.mp4

# 需要已配置兼容的 OpenVINO 图形处理器插件和驱动
./build/armor_demo --device GPU --output out/gpu.mp4
```

`bash run.sh` 带参数时将参数原样交给演示程序，默认的两个输出选项需自行传入。直接使用构建工具时可运行以下命令。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2
(cd build && ctest --output-on-failure)
./build/armor_demo --help
```

## 如何看画面

| 位置 | 可以检查什么 |
| --- | --- |
| 原画绿色点和轮廓 | 当前帧精修后的可用关键点、编号与单板首选位姿，例如 B3 代表蓝方 3 号 |
| 蓝色板面和白色中心 | 同一辆车的四块板当前估计及车体中心，包括暂时看不见的板 |
| 橙色板面 | 预测时刻离相机最近的一块板。默认画在未来 100 毫秒的位置 |
| 左下 `KEYPOINTS` | 放大一块板，按物理点号标注。`USE` 为可用点数，`PnP` 为参与首选位姿求解的点数 |
| 中下 `ARRIVAL CHECK` | 当前图像上叠加到期的历史预测。橙圈是此前发出的预测，绿点是本帧同一板面的观测。可直接检查两者偏差 |
| 右下 `TOP VIEW` | 俯视板位与运动状态。距离、转速、平移速度和观测年龄用米、弧度每秒、米每秒和毫秒表示 |

轮廓表示按灯距计算的发光框平面，不能直接当作机械受击区边界。右下角的 SEARCH、INIT、TRACK、COAST、LOST 依次表示尚无轨迹、正在确认、本帧有观测、短时靠历史外推和观测已过期。多车时下方细节窗只选一条轨迹，日志保留全部轨迹。

例如 30 帧/秒下，画面显示 `#66 > #69` 表示第 66 帧作出的 100 毫秒预测在第 69 帧接受检查。上方橙框仍是第 69 帧新发出的预测。全程从图像计算，程序不读取人工关键点、预先录好的位姿或未来观测。

## 为何使用十点

全边框侧视时，竖边容易被边框或相邻板挡住。若依赖横竖边延长线的交点，一条边消失就会同时影响两个角。这里在上、下两条直排各选四颗灯珠，另取左右竖排中点。即使竖排和两端都受到遮挡，内侧四点仍可能覆盖足够大的面积来求位姿。

![十个物理点的编号与位置](docs/points.svg)

1. **完整画面找板**。单个轻量网络预测框、编号、阵营、十点坐标和每个点的可用性。编号和阵营分别分类，无需预先裁图。
2. **回原图精修**。按候选位置读取亮线、灯珠、数字和周围纹理，复核编号并修正十点。局部小网络参数编进 C++，只加载一个 OpenVINO 图。
3. **求单板位姿**。利用灯距建立平面坐标，检查点的分布，剔除离群点。保留有效的平面位姿候选，结合重力和安装角降低正反倾斜混淆。
4. **持续估计整车**。单板位姿用于初始化等步骤。建立轨迹后将整车几何投影回原图，直接用关键点像素误差更新位置、朝向、速度和尺寸。
5. **预测未来各板**。由运动历史修正速度，检查匀速和周期运动，用同一个未来车心与转角重建四面。详见[每一步的输入、公式和失效条件](docs/algorithm.md)。

## 当前覆盖范围

| 对象 | 从整图自动识别 | 跟踪和预测 |
| --- | --- | --- |
| 普通车辆 | 红、蓝双方的 1、3、4、7 号 | 同色同号一条轨迹，四面、相邻 90°，预测到 0.5 秒 |
| 前哨站 | 缺少真实训练样本，需外部提供分类和点位 | 已有固定轴、三面、不同高度及启停模型，仅做过仿真验证 |
| 基地 | 缺少真实训练样本，需外部提供分类和点位 | 已有多块静止板的独立位姿滤波，仅做过仿真验证 |
| 2 号、5 号、熄灯、未知符号 | 未训练 | 无对应的端到端流程 |

**使用边界**

- 演示采用固定机位的近似标定。屏显的距离、车心和速度带有尺度误差。实车要换入实测内参、畸变、灯距和曝光时刻的相机位姿。移动相机需在 [C++ 接口](docs/integration.md) 中逐帧提供外参。
- 十个点可能共同偏移，误识别的灯阵也可能给出很小的重投影残差。当前实现未解决同色同号多目标分离、长遮挡后的跨轨迹身份恢复和任意板面布局。突然变向、急停、换板会影响预测。
- 单板输出原点为发光框中心。没有标定到实际受击面中心的偏移，也没有相机采集、云台通信、弹道或控制模块。仓库提供推理与回放，未包含训练集、训练工程和硬件驱动。
- 随附样片上有 174 次可比较的 100 毫秒预测，关键点投影偏差的中位数为 **1.56 像素**。这是与后续观测的图像一致性，无法换算成真实三维精度或命中率。[验证记录](docs/validation.md)给出统计口径、长时距结果和历史硬件数据。

## 代码入口

| 入口 | 职责 |
| --- | --- |
| [app/main.cpp](app/main.cpp) · [app/session.cpp](app/session.cpp) | 读视频、异步推理、按曝光时间推进跟踪、保存历史预测 |
| [app/overlay.cpp](app/overlay.cpp) · [app/record.hpp](app/record.hpp) | 绘制叠加画面，加载相机配置并导出逐帧记录 |
| [src/vision](src/vision) · [models](models) | 整图模型、解码、点位精修、平面位姿解算 |
| [src/local_digit](src/local_digit) · [src/local_align](src/local_align) | 编号与纹理复核、局部几何修正和内嵌权重 |
| [src/motion](src/motion) · [src/motion/base](src/motion/base) | 整车与前哨站跟踪预测、静止板滤波 |
| [tests](tests) | 单板、运动、静止板与样片回放测试 |

## 参考与致谢

感谢以下作者和团队公开分享模型设计与状态估计方法。

- **装甲板检测**　YOLO 关键点模型的设计参考了 [RoboMaster 社区分享的 0526 模型](https://bbs.robomaster.com/article/54091?source=13)。
- **初版预测器**　从单板位姿估计整车运动时，参考了 [RoboMaster 社区分享的扩展卡尔曼滤波（EKF）实现](https://bbs.robomaster.com/article/803315?source=4)。
- **当前预测器**　参考 [WUST-RM/awakening](https://github.com/WUST-RM/awakening)，采用迭代误差状态扩展卡尔曼滤波（**IESEKF**），直接用关键点的像素重投影误差更新整车状态。

## 许可证

版权所有 © 2027 [BUAA-Transistor-alg](https://github.com/BUAA-Transistor-alg)。

项目自有代码、说明、整图模型及内嵌参数按 [MIT 许可证](LICENSE) 发布。第三方依赖遵循各自许可证。RoboMaster 官方实拍素材、压缩节选及演示截图中的实拍画面归原权利人所有，**不在 MIT 授权范围内**。分发素材前请核实[官方来源及相关权限](samples/README.md)。本项目为独立实现。
