# -*- coding: utf-8 -*-
"""Build a compact media review from immutable run summaries and local previews."""
import argparse,html,json
from pathlib import Path

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--root',required=True);a=ap.parse_args();root=Path(a.root)
 data=json.loads((root/'results.json').read_text());blocks=[]
 for experiment in sorted(root.glob('conditioning_ablation_*/experiment.json')):
  folder=experiment.parent;summary=json.loads(experiment.read_text())
  preview=folder/'comparison.jpg'
  media='<img loading="lazy" src="'+html.escape(preview.relative_to(root).as_posix(),quote=True)+'">' if preview.exists() else ''
  blocks.append('<h2>固定输入的条件消融 '+html.escape(folder.name)+'</h2>'+media+'<details><summary>输入校验、各项质量与实验限制</summary><pre>'+html.escape(json.dumps(summary,ensure_ascii=False,indent=2))+'</pre></details>')
 for batch in sorted({key.split('/')[0] for key in data}):
  cards=[]
  for name in sorted(key.split('/')[1] for key in data if key.startswith(batch+'/')):
   key=batch+'/'+name;record=data[key];prefix='b'+str(int(batch.split('_')[1]))+'_'
   img=prefix+name+'_source.jpg'
   media=f'<img loading="lazy" src="{img}">' if (root/img).exists() else ''
   observations=prefix+name+'_observations.jpg'
   if (root/observations).exists():media+=f'<details><summary>原始观测候选</summary><img loading="lazy" src="{observations}"></details>'
   proxy=prefix+name+'_proxy.jpg'
   if (root/proxy).exists():media+=f'<details><summary>白模对照</summary><img loading="lazy" src="{proxy}"></details>'
   if (root/(prefix+name+'_white.mp4')).exists():media+=f'<video controls src="{prefix+name}_white.mp4"></video>'
   if (root/(prefix+name+'_generated.mp4')).exists():media+=f'<video controls src="{prefix+name}_generated.mp4"></video>'
   for package in record.get('local_downstream_packages',[]):
    package_path=(root/package).resolve();package_path.relative_to(root.resolve())
    if (package_path/'generated.mp4').exists():media+='<p>下游生成输出 '+html.escape(package)+'（接口成功与质量通过分别记录）</p><video controls src="'+html.escape(package+'/generated.mp4',quote=True)+'"></video>'
    if (package_path/'downstream_comparison.jpg').exists():media+='<details><summary>源视频 / 代理 / 下游对照</summary><img loading="lazy" src="'+html.escape(package+'/downstream_comparison.jpg',quote=True)+'"></details>'
   supplement=record.get('supplemental_projection_gate')
   gate='<p>后续源→白模空间复核：'+('通过' if supplement['passed'] else '拒绝；原修订结果保留，不能继续提交')+'</p>' if supplement else ''
   cards.append('<article><h3>'+html.escape(name)+'</h3><p>'+html.escape(record.get('status','unknown'))+'</p>'+gate+media+'<details><summary>质量记录</summary><pre>'+html.escape(json.dumps(record,ensure_ascii=False,indent=2))+'</pre></details></article>')
  blocks.append('<h2>'+batch+('</h2><p>复用 batch_002 视频，重新解析并合并头部与脸部观测；不是新生成样本。</p>' if batch=='batch_004' else '</h2>')+''.join(cards))
 output='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>SceneGenerator 通用链路测试</title><style>body{font:16px/1.6 system-ui;background:#121923;color:#e9eef4;margin:32px auto;max-width:1280px;padding:0 24px}article{background:#1e2938;padding:20px;margin:16px 0;border-radius:12px}img{max-width:100%;display:block}video{width:48%;max-height:600px}pre{white-space:pre-wrap;font-size:12px}a{color:#82caff}h2{margin-top:44px}</style><h1>通用数据链路：新场景测试与拒绝记录</h1><p>训练合格与接口成功分开判断。所有新例固定拟合参数，没有手工像素坐标；agent 仍负责语义定义、视觉审核。自动源动作、部件观测、硬渲染与下游空间门禁分别执行。</p><p>VPN 上传已恢复。木箱与红色工具箱的人物参考图被 PrivacyInformation 拒绝；独立无人物船例已完成生成。每条下游空间评估另列修订，接口成功不等于质量通过。所有新增样本仍未训练验收。</p><h2>VPN 恢复后的旧任务结果</h2><p>两条 Seedance 已完成。两条男性例动作与外观定性通过，补做定量检查后均因头部可见面积变化而拒绝。新源例箱盖中心误差 P90=0.0310 通过；冻结男性例箱盖也失败：头部可见面积变化超限、箱盖中心误差 P90=0.0922（门槛 0.06）。均未接受为训练数据。</p><video controls src="../iteration_v6/new_seedance_r1/generated.mp4"></video><video controls src="../iteration_v6/heldout_seedance_r2/generated.mp4"></video><details><summary>冻结例下游分割与源视频分割</summary><img src="heldout_downstream_masks.jpg"><img src="heldout_source_masks.jpg"></details><h2>实验解释</h2><p>batch_001：原始长文本、三种动作。batch_002：简短状态文本与新 seed，仅算探索。batch_003：沿用 batch_001 的 seed，使用简短文本；未见稳定改善。batch_004：复用 batch_002 的同一视频，只改变头部观测定义，不改几何参数。女性例 human head 只分出头发，因此测试显式 head ∪ face。拒绝的源视频不进入下游。</p>'''+''.join(blocks)+'<p>代码：SceneGenerator codex/general-scene-data；所有原始观测保留，运行视频与权重不入 Git。</p></html>'
 (root/'index.html').write_text(output)

if __name__=='__main__':main()
