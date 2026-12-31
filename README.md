# Campus Stereo Drive

《走进机器视觉》课程原型。输入为同一时刻的已校正双目图像和标定参数。输出为三类像素、局部地面高度、俯视网格以及从观测起点连续可达的车身中心区域。仅供离线研究，不能用于车辆控制。

## 第 4.7 节实验

KITTI Road 带标签样本按 um、umm、uu 三组分别抽 34、33、33 对作为开发组，再按相同数量留出另一组。两组不重号，种子为 42。相机参数按帧读取。这里是图像坐标系下的自划分实验，未提交官方测试集，也不保证采集路段相互独立。

![局部对照](scores/kitti/cases.png)

白线是局部标注，黄区是其中被误放的像素。第一行是路缘，第二行是车辆下沿。

|留出组方法|IoU %|道路召回率 %|未知 %|局部误放率 %|误放区域数|
|---|---:|---:|---:|---:|---:|
|仅语义|80.80|98.54|8.69|7.19|11/30|
|仅几何|63.23|87.32|52.09|13.98|22/30|
|直接取交集|77.79|86.50|9.91|2.99|9/30|
|可靠性融合|77.79|86.50|9.66|2.99|9/30|
|去掉显式左右校验|78.34|87.54|8.61|3.25|9/30|
|改用单一平面|77.70|86.28|9.66|2.95|9/30|

[汇总](scores/kitti/summary.csv) · [逐帧结果](scores/kitti/val.csv) · [逐区域计数](scores/kitti/obstacles.csv) · [误放去向](scores/kitti/change.csv) · [分距离往返误差](scores/kitti/val_distance.csv) · [30 张对照图](scores/kitti/examples) · [切分清单](scores/kitti/split.json)

在 GitHub 可直接浏览 README、图片和 CSV。下载项目后可打开 index.html 离线浏览。安装 requirements.txt 后运行 python audit.py 即可从逐帧和逐区域计数复核表格。

道路真值取 KITTI road 标签的蓝通道，有效区取红通道。未知不算可通行。先累加各帧分子分母再除。几何、交集和融合共用显式校验后的地面估计。交集用固定概率阈值，融合另考虑邻域、类别分差和负高度。两者可通行区域十分接近，未证明融合优于交集。往返误差表示匹配自洽程度，不能替代真实深度误差。

[annotations.json](annotations.json) 记录了我们从 30 帧图像中选取的 30 处局部障碍标注，每帧一处，共覆盖 54,043 个像素。与官方道路标签有 176 像素边界重叠。只要轮廓内至少一个像素被放行即计一处。融合使 1,792 个原误放像素转为未知，475 个转为不可通行，仍误放 1,617 个。100 帧中的 44 帧未能从最近观测行开始连通，缺测也会导致中断。两个 profile.csv 记录图中实例的水平截面，深度和高度单位为米，NaN 表示缺测。

## 复现道路基准

Python 3.12，从项目根目录运行。分别下载[左图、标定与标签](https://s3.eu-central-1.amazonaws.com/avg-kitti/data_road.zip)和[右图](https://s3.eu-central-1.amazonaws.com/avg-kitti/data_road_right.zip)，不解压，放在 data 文件夹。首次下载模型需要网络，也可在 predict.py 命令末尾加 --model 本地权重目录。网络输入宽度 960，保留纵横比并恢复原图尺寸，双目匹配用原分辨率。原始序列 6 对演示使用宽度 1280，单独统计。

    python -m pip install -r requirements-model.txt
    python predict.py data
    python benchmark.py data --jobs 2
    python summarize.py data
    python audit.py
    python cases.py data
    python viewer.py

cases.py 在 Windows 默认使用 SimHei，其他系统请设置环境变量 CJK_FONT 指向中文字体。变更模型或数据后请使用干净的 cache 目录。需要数 GB 可用磁盘。

### Cityscapes 接口

只做了模拟目录读取测试，没有 Cityscapes 实测结果。请使用获准下载的 [Cityscapes](https://www.cityscapes-dataset.com/downloads/) 数据，根目录下应有 leftImg8bit、rightImg8bit、gtFine、camera，各自包含 train 和 val 城市子目录。按文件名排序后用种子 42 打乱，各取 100 帧，不保证均匀覆盖城市。运行 predict.py 后按 cache/city/split.json 的 val 清单选择待标注原图，参考 annotations.json 在 city_annotations.json 中按原图坐标记录多边形。无该文件时不计算障碍误放。不要向仓库提交受限数据或派生图像。

    python predict.py CITY_ROOT --kind city
    python benchmark.py CITY_ROOT --kind city --jobs 2
    python summarize.py CITY_ROOT --kind city

结果写入 scores/city/。道路用 labelId 7。新相机应先在开发组检查采集高度和视差范围。audit.py 和 cases.py 仅用于 KITTI。

KITTI Road 来源为 Fritsch, Kühnl & Geiger, A New Performance Measure and Evaluation Benchmark for Road Detection Algorithms, ITSC 2013。[官方说明](https://www.cvlibs.net/datasets/kitti/eval_road.php)。样本图片、裁剪、覆盖图及局部标注沿用原作者 CC BY-NC-SA 3.0 许可。


## 原始序列的六帧演示

完整解压，双击 index.html，无需联网或安装 Python。切换 6 个帧号、4 种方法和 2 个消融设置。下方可以选择双车间距和前后错位。若浏览器禁用本地脚本，可直接看 result/020/overlay.png、result/020/bev.png、corridors.png 和 result/width.csv。framework.pdf 为报告图 3。请勿单独移动网页。

## 复现实验

在解压目录打开终端，建议使用 Python 3.12 的独立环境。Windows 可用 py -3.12 -m venv .venv，随后在 cmd 中执行 .venv\Scripts\activate。macOS/Linux 可用 python3 -m venv .venv 和 source .venv/bin/activate。

### 1. 不下载模型

    python -m pip install -r requirements.txt
    python -m unittest -v
    python check_width.py
    python replay.py

首次安装依赖需联网。check_width.py 重新计算 56 行宽度数据。replay.py 读取第 20 帧的真实左右图和缓存的 SegFormer 道路概率、人行道概率、最高类别与置信度，重新执行双向匹配、地面估计、融合、投影和可达性检查，写到 replay/。程序逐元素比较原结果，输出 fusion、grid、reach 的一致比例。此步跳过神经网络推理。

### 2. 从原始图像运行 SegFormer-B0

    python -m pip install -r requirements-model.txt
    python drive.py --left example/left.png --right example/right.png --camera kitti.json --out new_result

此步重新运行网络。首次运行需能下载 Hugging Face 上的 NVIDIA 权重，或传入 --model 本地模型目录。仅使用可信模型来源。包内未附权重。示例环境为 Linux、Python 3.12、NumPy 2.6.0、OpenCV 5.1.0、PyTorch 2.7.1 CPU 和 Transformers 4.51.3，版本和硬件差异可能改变局部边界。

自己的数据需事先校正，左右同尺寸、同主点。相机 JSON 与 kitti.json 同结构，fx、fy、cx、cy 单位为像素，baseline 和 height 单位为米。当前视差范围 0 至 127 像素，针对样例调整过，新相机需重设搜索范围与高度先验。可选 --gt labels.npz 需包含三个原图大小的数组：road 二值道路、instances 非负障碍实例编号（0 为背景）和 roi 二值评价区域。程序将输出 IoU、召回率、未知占比、障碍误放像素比例和被误放的实例个数。空分母记为 null。

### 3. 六帧批量复现

在 KITTI Raw 下载 2011_09_26_drive_0001 的 synced+rectified ZIP，无需解压。以下命令会重新生成 result 下同名结果及网页，请先保留原始副本。

    python sample.py 2011_09_26_drive_0001_sync.zip
    python check_width.py
    python viewer.py

sample.py 可追加本地模型目录作为第二个参数。复现图 4 另需 pip install matplotlib，执行 python plots.py "中文字体文件路径"，如 Windows 的 C:\Windows\Fonts\simhei.ttf。图 3 使用第 20 帧的输出，图面中左列为原始左右图，中列为道路概率与视差，右侧为融合叠加图和俯视图。

## 怎样理解结果

- 帧号 0、20、40、60、80、100 来自同一个原始序列，使用 image_02、image_03 和 2011_09_26 标定 P_rect_02/03，基线取水平平移项之差除以焦距。安装高度 1.65 m 为拟合先验。每帧都有 4 个分段平面。这里只检查流程，未对这 6 帧给出道路真值精度，也未完成报告计划的 Cityscapes 抽样及标注。
- 压缩包保留全部六帧的 PNG、JSON 和第 20 帧的完整数组。其余五帧数组可用 sample.py 重新生成。result/帧号/arrays.npz 保存概率、视差、一致性掩码、高度、三态结果、俯视网格、可达车心布尔数组和逐排最大连续宽度。summary.json 中 pixels 数组顺序为未知、可通行、不可通行。no_lr 仅关闭显式往返校验，global_plane 改用单平面。比较方法共用网络输出和视差。直接交集的可通行条件为道路概率至少 0.60 且接近有效地面。
- 双向视差往返偏差不超过 1 像素。相机坐标向右、下、前为正。分段区间为 4–10、10–16、16–24、24–35 m，RANSAC 随机种子 42。地面残差在 8.5 cm 内视为贴地，至少 18 个相连像素高出 12 cm 视为凸起。仅高置信非路面可在视差缺失时独立判为不可通行。分段拟合失败或测量不足时不凭道路概率放行。
- 实景俯视网格覆盖前方 6–26 m、左右各 6 m，分辨率 10 cm。同格冲突优先保留障碍，未观测格不放行。黄色从最近观测行的中心开始，每向前一排最多横移一格。此近似没有考虑车长、转弯半径、动力学和动态障碍。远处稀疏采样可能导致可达区域过早终止。
- 控制实验采用 6 m 宽道路，两侧车辆各长 4 m，入口前留 1 m。间距取 2.00、2.10、2.15、2.20、2.25、2.30、2.40 m，错位取 0、2、4、6 m。错位小于 4 m 时真实最窄宽度为间距 g，否则为 3 + g/2。边界上的格心算入通道。width_ok 与 grid_width_ok 只比较最窄净宽是否达到 2.20 m，reachable 另要求车心逐排连续。first_stop_m 为空表示未受阻。
- 分辨率 5 cm 和 10 cm 的净宽判断分别符合 26/28、24/28，最大绝对宽度误差分别为 5 cm、10 cm。错例来自网格边界取整。间距 2.00 m、错位 4 m 时，每排宽度都达标，但车心不能瞬时横移。错位 6 m 时有足够过渡空间。这些数字不能推断真实道路的识别精度。

## 数据和模型

KITTI Raw，Geiger A., Lenz P., Stiller C., Urtasun R. Vision Meets Robotics: The KITTI Dataset. IJRR, 2013. https://www.cvlibs.net/datasets/kitti/raw_data.php

样例双目图像版权归 KITTI 原作者，图像及其衍生可视化（缩放、着色、叠加和框架图内示例）按 CC BY-NC-SA 3.0 提供，仅供非商业使用，保留署名并以相同许可分享。https://creativecommons.org/licenses/by-nc-sa/3.0/

预训练模型 https://huggingface.co/nvidia/segformer-b0-finetuned-cityscapes-1024-1024 。权重使用遵循原模型条款。此项目未附 Cityscapes 原图或模型参数。
