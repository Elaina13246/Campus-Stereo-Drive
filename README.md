# Campus Stereo Drive

道路两侧各停着一辆车，中间只剩 2 米。把其中一辆往前挪几米，能给接驳车腾出一条通道吗？

在《走进机器视觉》课程项目中，我们用 SegFormer-B0 识别路面，用双目图像估计障碍物相对路面的高度，再从俯视图上判断车身能否沿着通道连续通过。整个过程在离线图像上完成。

[方法总图](framework.pdf) · [道路实验结果](scores/kitti/summary.csv) · [30 张局部对照图](scores/kitti/examples) · [通道宽度测试](result/width.csv)

下载并解压整个仓库，双击 `index.html` 即可离线查看结果。页面上方可以逐张对照障碍轮廓，下方可以切换街景帧、比较不同方法，或调整两车间距和前后位置。浏览已有结果无需安装 Python。

## 路缘和车身下沿识别得怎么样？

![两处障碍的原图、语义分割与融合结果](scores/kitti/cases.png)

白线圈出待检查的障碍区域，黄色表示其中被系统判为可通行的部分。第一行的路缘与路面颜色接近，加入双目测量后，误放像素从 1,001 个减少到 282 个。第二行的车身下沿原有 111 个误放像素，融合后只剩 1 个。

这两处变化的原因有所不同。路缘处有 670 个像素转为未知，车身下沿则有 88 个像素被明确判为不可通行。下表把道路召回率、未知区域占比和障碍误放率放在一起，便于比较各方法保留了多少道路，又放行了多少障碍。

### KITTI Road 留出组结果

我们从 KITTI Road 的三个场景类别 `um`、`umm`、`uu` 中分别抽取 34、33、33 对图像组成开发组，再按相同数量抽取 100 对作为留出组。随机种子为 42，按图像编号划分，同一路段可能出现在两组中。各方法使用相同的留出图像和逐帧标定参数。

| 方法 | 道路 IoU（%） | 道路召回率（%） | 未知占比（%） | 局部误放率（%） | 误放区域数 |
|---|---:|---:|---:|---:|---:|
|仅语义|80.80|98.54|8.69|7.19|11/30|
|仅几何|63.23|87.32|52.09|13.98|22/30|
|直接取交集|77.79|86.50|9.91|2.99|9/30|
|可靠性融合|77.79|86.50|9.66|2.99|9/30|
|去掉显式左右校验|78.34|87.54|8.61|3.25|9/30|
|改用单一平面|77.70|86.28|9.66|2.95|9/30|

与仅使用语义分割相比，融合后局部误放率从 **7.19% 降到 2.99%**，道路召回率也从 **98.54% 降到 86.50%**。原先误放的 3,884 个像素中，1,792 个转为未知，475 个转为不可通行，余下 1,617 个仍被放行。

直接取交集和可靠性融合得到的可通行区域很接近。按表中精度，两种方法的道路 IoU、召回率和局部误放率相同，未知占比相差 0.25 个百分点。表中最后两行分别考察左右校验和分段地面拟合对融合结果的影响。

[汇总](scores/kitti/summary.csv) · [逐帧结果](scores/kitti/val.csv) · [逐区域计数](scores/kitti/obstacles.csv) · [误放去向](scores/kitti/change.csv) · [分距离往返误差](scores/kitti/val_distance.csv) · [30 张对照图](scores/kitti/examples) · [切分清单](scores/kitti/split.json)

### 指标怎么算

**道路识别。** KITTI 道路标签的红色通道标出有效评价范围，蓝色通道标出道路。我们把预测为可通行的像素作为道路预测，分别统计它与标注道路的交集和并集。汇总全部留出帧后，交集占并集的比例为 IoU，交集占标注道路的比例为召回率。未知占比以全部有效像素为分母。

**局部障碍。** [annotations.json](annotations.json) 记录了从留出组 30 帧图像中选取的 30 处局部障碍标注，每帧一处，共覆盖 54,043 个像素。其中 176 个像素与 KITTI 道路标注在边界处重叠。局部误放率是这些轮廓内被判为可通行的像素比例。一处轮廓内只要有一个像素被放行，就计入误放区域数。

**双目匹配。** 从左图的一个像素出发，在右图找到对应点，再反向匹配回左图。返回位置与起点的距离就是往返误差。我们按估计距离分组，以像素为单位统计这一误差，观察左右匹配的一致性。

## 两车之间的通道有多宽？

![两车并排、部分错开和完全错开时的可达区域](corridors.png)

接驳车宽 1.80 m，两侧各留 0.20 m，直行所需的净宽为 **2.20 m**。图中两辆停靠车辆的横向间距固定为 2.00 m。绿色表示车身中心可以连续到达的位置，红线标出首次受阻的位置。

- 两车并排时，入口就窄了 20 cm。
- 右车前移 2 m 后，车辆可以进入通道，在入口前方 2 m 处受阻。
- 右车前移 6 m 后，两辆车之间留出了横向调整的空间，车身中心可以连续通过。

当两车错开 4 m 时，两车的前后边缘恰好对齐，沿途每个横截面的净宽都够，但相邻两排允许车身中心通过的位置相隔太远。再向前挪 2 m，车身就有空间逐步横移。

### 网格分辨率对判断的影响

我们在 6 m 宽的道路两侧各放置一辆长 4 m 的车，入口前留出 1 m。横向间距取 2.00、2.10、2.15、2.20、2.25、2.30、2.40 m，纵向错位取 0、2、4、6 m，共 28 种组合。设横向间距为 *g* 米，两车纵向重叠时，最窄处宽度为 *g* 米。完全错开后，最窄处位于车身和对侧路缘之间，宽度为 3 + *g*/2 米。

| 网格边长 | 净宽判断与实际尺寸相符的场景 | 最大绝对宽度误差 |
|---|---:|---:|
| 5 cm | 26/28 | 5 cm |
| 10 cm | 24/28 | 10 cm |

误差主要出现在网格边界。例如，实际间距为 2.10 m 时，10 cm 网格两侧各有一个格子的中心恰好落在障碍边界上。程序将这两个格子计入通道，得到 2.20 m，正好达到放行门槛。

[width.csv](result/width.csv) 中的 `width_ok` 和 `grid_width_ok` 分别按实际尺寸和网格估计值判断净宽是否达标。`reachable` 记录车身中心能否连续通过，`first_stop_m` 记录首次受阻位置，空白表示全程通过。

## 从双目图像到俯视网格

[报告图 3](framework.pdf) 展示了 KITTI Raw 第 20 帧的处理过程。可以对照查看[道路概率](result/020/prob.png)、[视差](result/020/disparity.png)、[融合结果](result/020/overlay.png)和[俯视网格](result/020/bev.png)。

1. **识别道路。** SegFormer-B0 对左图进行语义分割。KITTI Road 实验将图像等比例缩放至 960 像素宽，六帧演示使用 1280 像素宽。预测结果恢复到原图尺寸后，与原分辨率的视差图逐像素对齐。
2. **估计局部地面。** StereoSGBM 计算双向视差，保留往返误差在 1 像素以内的匹配点。相机坐标轴依次向右、向下、向前。RANSAC 从近到远拟合 4–10、10–16、16–24、24–35 m 四段地面，随机种子为 42。离地高度绝对值在 8.5 cm 以内的点视为贴地，至少 18 个相连像素高出地面 12 cm 或更多时标记为凸起。
3. **融合语义和高度。** 仅几何、直接取交集和可靠性融合共用同一份地面估计。直接取交集要求道路概率至少为 0.60，且测量点贴地。融合方法还参考邻域道路概率、道路与人行道的得分差，以及低于地面的异常程度。深度缺失时，置信度高的非道路区域仍可标为不可通行，其余位置保留为未知。
4. **寻找连续通道。** 俯视网格覆盖车前 6–26 m、左右各 6 m，网格边长为 10 cm。同一格内优先保留障碍，只有确认可通行的格子参与净宽计算。从最近一排的中点出发，每前进一排最多横移一格，黄色标出连续可达的车身中心位置。

在 100 对留出样本中，有 44 对在起始行就没有找到以车辆中线为中心、宽度达到 2.20 m 的连续通行带。测量空缺也会截断通道，尤其是在采样稀疏的远处。这里考察的是静态场景中的横向净宽与连通性，车辆长度、转弯半径和动态避障属于后续轨迹规划问题。

## 复现实验

以下命令均在项目根目录运行。示例环境为 Linux、Python 3.12、NumPy 2.6.0、OpenCV 5.1.0、PyTorch 2.7.1 CPU 和 Transformers 4.51.3。

### 用已有结果复核表格

```bash
python -m pip install -r requirements.txt
python audit.py
python -m unittest -v
python check_width.py
python replay.py
```

`audit.py` 根据逐帧和逐区域计数核对表格。`check_width.py` 重新计算 56 条网格测试记录。`replay.py` 读取第 20 帧的双目图像和缓存的语义预测，从双向匹配开始重新计算，在 `replay/` 下保存结果，并输出融合分类、俯视网格和可达区域与原结果逐元素一致的比例。

### 从双目图像运行完整流程

```bash
python -m pip install -r requirements-model.txt
python drive.py --left example/left.png --right example/right.png --camera kitti.json --out new_result
```

首次运行时程序会从 Hugging Face 下载模型。使用本地权重时，在命令末尾添加 `--model 本地模型目录`。

如需更换双目图像，请使用同一时刻拍摄、经过极线校正、尺寸和主点一致的左右图。相机参数参照 [kitti.json](kitti.json) 填写，`fx`、`fy`、`cx`、`cy` 以像素为单位，`baseline` 和 `height` 以米为单位。示例视差搜索范围为 0–127 像素，更换相机后可根据基线、焦距和目标距离调整搜索范围，并填入实际安装高度。

可选参数 `--gt labels.npz` 接收三个与原图等大的数组。用 `road` 表示二值道路标签，`instances` 表示障碍实例编号（0 为背景），`roi` 表示有效评价范围。指标分母为零时，结果记为 `null`。

### 复现 KITTI Road 实验

下载[左图、标定与标签](https://s3.eu-central-1.amazonaws.com/avg-kitti/data_road.zip)和[右图](https://s3.eu-central-1.amazonaws.com/avg-kitti/data_road_right.zip)，将两个 ZIP 原样放入 `data/`。预留数 GB 磁盘空间。切换模型或数据时，请先将旧的 `cache/` 目录移到别处。

```bash
python predict.py data
python benchmark.py data --jobs 2
python summarize.py data
python audit.py
python cases.py data
python viewer.py
```

结果保存在 `scores/kitti/`。`cases.py` 生成报告图 4 和两份以 `_profile.csv` 结尾的水平截面记录。深度和高度以米为单位，缺测值记为 `NaN`。Windows 默认使用 SimHei，其他系统可将环境变量 `CJK_FONT` 设为中文字体文件路径。

### 复现 KITTI Raw 六帧演示

下载 `2011_09_26_drive_0001` 的 synced+rectified 压缩包，保留 ZIP 格式。以下命令会更新 `result/` 下的同名结果和离线网页。

```bash
python sample.py 2011_09_26_drive_0001_sync.zip
python check_width.py
python plots.py "中文字体文件路径"
python viewer.py
```

`sample.py` 选取第 0、20、40、60、80、100 帧，读取 `image_02` 和 `image_03`。基线由标定矩阵 `P_rect_02` 与 `P_rect_03` 的水平平移项之差除以焦距得到，安装高度先验为 1.65 m。可将本地模型目录作为第二个参数传入。`plots.py` 绘制双车通道示意图。

每帧的 `summary.json` 按未知、可通行、不可通行的顺序记录像素数。`no_lr` 表示去掉显式往返校验，`global_plane` 表示改用单一地面平面。仓库保留六帧的图片、统计结果和第 20 帧的完整数组。运行 `sample.py` 可生成全部六帧的 `arrays.npz`，其中包括概率、视差、一致性掩码、离地高度、分类结果、俯视网格、可达车心和逐排最大连续宽度。

### Cityscapes 数据接口

Cityscapes 接口已通过模拟目录读取测试。上文的道路评价结果来自 KITTI Road。使用获准下载的 [Cityscapes 数据](https://www.cityscapes-dataset.com/downloads/) 时，将 `CITY_ROOT` 替换为数据根目录，其中应有 `leftImg8bit`、`rightImg8bit`、`gtFine` 和 `camera` 四个目录，各自包含 `train` 和 `val` 下的城市子目录。

```bash
python predict.py CITY_ROOT --kind city
python benchmark.py CITY_ROOT --kind city --jobs 2
python summarize.py CITY_ROOT --kind city
```

程序按文件名排序，以种子 42 打乱顺序，从训练集和验证集各取 100 帧，以 `labelId 7` 表示道路。若要统计局部障碍误放率，可在最后一步前根据 `cache/city/split.json` 的验证清单选图，参照 [annotations.json](annotations.json) 将原图坐标写入 `city_annotations.json`。结果保存在 `scores/city/`。请按数据许可在本地管理原图及派生图像。

## 数据与模型

- [KITTI Road](https://www.cvlibs.net/datasets/kitti/eval_road.php) · Fritsch, Kühnl & Geiger. *A New Performance Measure and Evaluation Benchmark for Road Detection Algorithms*. ITSC, 2013.
- [KITTI Raw](https://www.cvlibs.net/datasets/kitti/raw_data.php) · Geiger, Lenz, Stiller & Urtasun. *Vision Meets Robotics: The KITTI Dataset*. IJRR, 2013.
- [SegFormer-B0](https://huggingface.co/nvidia/segformer-b0-finetuned-cityscapes-1024-1024) · NVIDIA 发布的 Cityscapes 微调权重，使用时遵循模型页面所列条款。

KITTI 样例图片及其裁剪、叠加图和局部标注沿用 [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/) 许可。分享时请保留署名，限于非商业用途，并按相同许可发布衍生内容。
