import json,csv
from pathlib import Path
frames={p.parent.name:json.loads(p.read_text()) for p in sorted(Path('result').glob('*/summary.json'))}
with open('result/width.csv') as f: widths=list(csv.DictReader(f))
html="""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>双目道路感知实验</title>
<style>
body{max-width:1080px;margin:32px auto;padding:0 18px;color:#173550;font:16px/1.65 system-ui,sans-serif}h1{font-size:clamp(20px,4vw,32px)}h2{font-size:21px;border-top:1px solid #c4d5de;padding-top:18px}select{font:inherit;color:inherit;padding:4px 9px;background:white;border:1px solid #96adbe;border-radius:5px;margin:4px 16px 4px 0}figure{margin:0}img{width:100%;display:block}figcaption{margin:6px 0;font-weight:600}a{color:#116793}.dual{display:grid;grid-template-columns:1fr 1fr;gap:14px}.pair{display:grid;grid-template-columns:3fr 1fr;gap:18px}#bev{image-rendering:pixelated}small{color:#506478}output{display:block;background:#edf6f6;padding:10px 12px;margin:12px 0}footer{margin:30px 0;font-size:14px} @media(max-width:650px){.dual,.pair{display:block}#bev{width:45%}}
</style>
<h1>双目立体视觉与 SegFormer 道路感知实验</h1>
<p>KITTI 原始序列 2011_09_26_drive_0001 · 6 对校正图像 · 离线结果浏览</p>
<label>帧号 <select id="frame"></select></label>
<label>对照方法 <select id="method"><option value="fusion">可靠性融合</option><option value="semantic">仅语义</option><option value="geometry">仅几何</option><option value="intersection">直接交集</option><option value="no_lr">去掉显式左右检查</option><option value="global_plane">全局平面</option></select></label>
<div class="pair"><div>
<figure><figcaption>融合叠加图</figcaption><img id="overlay"></figure>
<figure><figcaption id="caption"></figcaption><img id="map"></figure></div>
<figure><figcaption>融合后的俯视网格</figcaption><img id="bev"></figure></div>
<output id="summary"></output>
<small>绿为可通行，橙红为不可通行，蓝灰为未知。俯视图由下向上为车前 6 至 26 m，黄为连续可达的车身中心。方法切换仅改变对照图和像素统计。比例按整帧计算，不表示准确率。</small>
<div class="dual"><figure><figcaption>道路概率 · 蓝低红高</figcaption><img id="prob"></figure><figure><figcaption>左右检查后的视差 · 暖色较近</figcaption><img id="disparity"></figure></div>
<h2>已知尺寸的双车通道</h2>
<p>车宽 1.80 m，两侧各留 0.20 m。以下三图固定横向间距 2.00 m，绿色为可达车心，红线表示首次受阻。下方可查询全部 56 次网格测试。</p>
<img src="corridors.png" alt="三种停车位置">
<label>横向间距（米） <select id="gap"></select></label><label>纵向错位（米） <select id="offset"></select></label>
<output id="answer"></output>
<p>每一排都够宽时，车身中心仍可能无法连续横移。试试间距 2.00 m、错位 4 m 和 6 m 的差别。<a href="result/width.csv">查看原始数据</a></p>
<footer>课程原型，仅用于离线分析。KITTI © A. Geiger, P. Lenz, C. Stiller, R. Urtasun · <a href="https://creativecommons.org/licenses/by-nc-sa/3.0/">CC BY-NC-SA 3.0</a> · 模型 nvidia/segformer-b0-finetuned-cityscapes-1024-1024</footer>
<script>
const frames=FRAMES, rows=ROWS, el=id=>document.getElementById(id);
function add(id,values){for (let v of values) el(id).add(new Option(v,v))}
add('frame',Object.keys(frames).sort());el('frame').value='020';
add('gap',[...new Set(rows.map(x=>x.gap_m))]);add('offset',[...new Set(rows.map(x=>x.offset_m))]);
function update(){
 const k=el('frame').value, m=el('method').value, d=frames[k];
 for(let id of ['prob','overlay','disparity','bev','map'])
   el(id).src='result/'+k+'/'+(id=='map'?m:id)+'.png';
 el('caption').textContent=el('method').selectedOptions[0].text+' · 像素分类';
 let [u,f,b]=d.pixels[m],pct=n=>(100*n/(u+f+b)).toFixed(2)+'%';
 el('summary').textContent='可通行 '+pct(f)+'　不可通行 '+pct(b)+'　未知 '+pct(u)+'　左右检查通过 '+(100*d.lr_fraction).toFixed(2)+'%';
 el('answer').innerHTML=rows.filter(x=>x.gap_m==el('gap').value&&x.offset_m==el('offset').value).map(x=>Number(x.cell_m)*100+' cm 网格　实际最窄 '+x.true_min_m+' m　估计 '+x.grid_min_m+' m　'+(x.width_ok==x.grid_width_ok?'净宽判断一致':'净宽判断有误')+'　'+(x.first_stop_m===''?'连续可达':'在 '+x.first_stop_m+' m 处受阻')).join('<br>');
}
document.querySelectorAll('select').forEach(s=>s.onchange=update);update();
</script></html>"""
from pathlib import Path
import csv
root=Path('scores/kitti')
if (root/'summary.csv').exists():
    names=['仅语义','仅几何','直接取交集','可靠性融合','去掉左右校验','改用单一平面']
    table='<h2>道路基准 · 留出组 100 对</h2><p>另用 100 对开发图像。下表百分比按像素汇总。误放率取 30 处局部标注内被放行的像素比例，误放数按至少一个像素被放行计。</p><div style="overflow:auto"><table style="width:100%;text-align:center;border-block:1px solid"><tr><th>方法</th><th>IoU %</th><th>召回率 %</th><th>未知 %</th><th>误放率 %</th><th>误放数</th></tr>'
    with open(root/'summary.csv') as f:
        for label,line in zip(names,[a for a in csv.DictReader(f) if a['split']=='val']):
            vals=[label]+[f'{float(line[x]):.2f}' for x in ['iou_pct','recall_pct','unknown_pct','obstacle_error_pct']]+[line['objects_hit']]
            table+='<tr>'+''.join('<td>'+v+'</td>' for v in vals)+'</tr>'
    table+='</table></div><p>融合减少了 2,267 个误放像素。其中 1,792 个转为未知，475 个判为不可通行。道路召回率下降了 12.04 个百分点。</p><img src="scores/kitti/cases.png" alt="障碍误放对比"><small>白线为局部标注边界，黄色为误放像素。</small>'
    table+='<p>样本 <select id="caseid" onchange="document.getElementById(\'compare\').src=this.value">'
    items=sorted((root/'examples').glob('*.jpg'))
    for x in items:table+=f'<option value="{x.as_posix()}">{x.stem}</option>'
    table+=f'</select> 上排为原图、语义，下排为深度、融合。黄线表示标注范围。</p><img id="compare" src="{items[0].as_posix()}"><h2>原始序列演示</h2>'
    html=html.replace('</h1>','</h1>'+table)

Path('index.html').write_text(html.replace('FRAMES',json.dumps(frames)).replace('ROWS',json.dumps(widths)),encoding='utf8')
