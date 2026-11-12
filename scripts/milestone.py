#!/usr/bin/env python3
"""Build a reproducible Overleaf bundle from completed, verified experiment files."""
import argparse
from datetime import datetime, timezone
import hashlib
import html
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import textwrap
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Patch
import numpy as np
from ag_pruning.analysis import average_ranks

NAVY='#233b53'; TEAL='#248788'; ORANGE='#c9653e'; GRAY='#b9c2cb'
CMAP=LinearSegmentedColormap.from_list('effects',['#267c9e','#f6f3ed','#c45e35'])
METHODS={'direct_attribution':('Direct / target',False), 'circuit_tracer_node_influence':('Influence / target',False),
         'margin_direct_attribution':('Direct / margin',True),'circuit_tracer_margin_influence':('Influence / margin',True)}

def tex(value):
    escape={'\\':r'\textbackslash{}','&':r'\&','%':r'\%','$':r'\$','#':r'\#','_':r'\_','{':r'\{','}':r'\}','~':r'\textasciitilde{}','^':r'\textasciicircum{}'}
    return ''.join(escape.get(c,c) for c in str(value))

def number(x):
    return '--' if x is None else f'{x:.3f}'

def read(path):
    return json.loads(path.read_text())

def save(fig,out,stem):
    for ext in ['pdf','png']:
        fig.savefig(out/f'{stem}.{ext}',dpi=240,bbox_inches='tight',facecolor='white')
    plt.close(fig)

def clean_axes(ax):
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',color='#e7ebee',linewidth=.5,zorder=0)
    ax.set_axisbelow(True)

def resolve_graph(directory,config):
    if (directory/'graph.pt').exists(): return directory/'graph.pt'
    value=config.get('source_graph') or config.get('graph_run_dir')
    return (ROOT/Path(value)/'graph.pt') if value else None

def load_example(directory,analysis_out):
    summary_path=directory/'summary.json'
    if not summary_path.exists(): raise ValueError('no completed label summary')
    summary=read(summary_path)
    if summary.get('status')!='individual_knockouts_validated' or summary.get('all_checks_passed') is not True:
        raise ValueError('label completion/checks not passed')
    labels=directory/'labels.jsonl'
    if not labels.exists(): labels=directory/'knockouts.jsonl'
    data=labels.read_bytes()
    if not data.endswith(b'\n'): raise ValueError('unfinished label append')
    rows=[json.loads(line) for line in data.splitlines() if line.strip()]
    if len(rows)!=summary['sample_size']: raise ValueError('label count differs from successful summary')
    baseline=read(directory/'baseline.json');config=read(directory/'config.resolved.json')
    if any(r['baseline_margin']!=baseline['baseline_margin'] for r in rows): raise ValueError('baseline differs from label rows')
    checks=read(directory/'sanity_checks.json')
    if not checks or not all(c.get('passed') is True for c in checks.values()): raise ValueError('sanity checks missing or failed')
    command=[sys.executable,str(ROOT/'scripts/analyze.py'),str(labels),'--out',str(analysis_out)]
    alignment=directory/'alignment'
    if (alignment/'alignment.json').exists(): command += ['--alignment',str(alignment)]
    subprocess.run(command,check=True,capture_output=True,text=True)
    metrics=read(analysis_out/'metrics.json')
    prompt=baseline.get('prompt') or config.get('prompt') or config.get('model',{}).get('prompt')
    graph=resolve_graph(directory,config)
    if not prompt and graph and graph.exists(): prompt=read(graph.parent/'baseline.json')['prompt']
    if not prompt: raise ValueError('exact prompt provenance unavailable')
    name=(prompt.get('input_word','')+' / '+prompt['expected_continuation']) if prompt['family']=='antonyms' else 'France / Paris'
    hashes={str(directory/f):hashlib.sha256((directory/f).read_bytes()).hexdigest()
            for f in [labels.name,'summary.json','baseline.json','config.resolved.json','sanity_checks.json']}
    if graph and graph.exists():
        digest=hashlib.sha256(graph.read_bytes()).hexdigest()
        if config.get('source_graph_sha256') and digest!=config['source_graph_sha256']:
            raise ValueError('source graph checksum mismatch')
        hashes[str(graph)]=digest
    return {'id':prompt['id'],'name':name,'prompt':prompt,'directory':directory,'rows':rows,'summary':summary,
            'baseline':baseline,'metrics':metrics,'graph':graph,'hashes':hashes}

def pipeline(out):
    fig,ax=plt.subplots(figsize=(10,1.7));ax.set(xlim=(-.1,10.05),ylim=(0,1.7));ax.axis('off')
    blocks=[('01','PROMPTS','Single-token answers',NAVY),('02','GRAPHS','Gemma + GemmaScope',NAVY),
            ('03','INTERVENTIONS','Measured feature effects',TEAL),('04','LEARNED PRUNING','GNN: future work',ORANGE)]
    for i,(n,title,subtitle,color) in enumerate(blocks):
        x=i*2.55
        box=FancyBboxPatch((x,.25),2.25,1.15,boxstyle='round,pad=0.04,rounding_size=.08',facecolor='#f4f6f8',edgecolor=color,linewidth=1,linestyle='--' if i==3 else '-')
        ax.add_patch(box);ax.text(x+.13,1.13,n,color=color,fontsize=13,fontweight='bold')
        ax.text(x+.13,.82,title,color=color,fontsize=9,fontweight='bold');ax.text(x+.13,.5,subtitle,fontsize=8,color=NAVY)
        if i<3: ax.annotate('',(x+2.51,.83),(x+2.3,.83),arrowprops={'arrowstyle':'->','color':GRAY})
    save(fig,out,'pipeline')

def plots(example,index,out):
    metrics=example['metrics'];points=metrics['points'];n=len(points)
    methods=list(metrics['baselines']);fig,axes=plt.subplots(1,len(methods),figsize=(3.2*len(methods),3.05),squeeze=False)
    y=np.asarray(average_ranks([abs(p['knockout_effect']) for p in points]))/n
    for ax,key in zip(axes[0],methods):
        field={'direct_attribution':'attribution','circuit_tracer_node_influence':'influence','margin_direct_attribution':'margin_attribution','circuit_tracer_margin_influence':'margin_influence'}[key]
        values=[abs(p[field]) for p in points]
        x=np.asarray(average_ranks(values))/n
        ax.plot([0,1],[0,1],color=GRAY,lw=.8,ls='--');ax.scatter(x,y,c=TEAL if METHODS[key][1] else NAVY,s=18,alpha=.7,edgecolors='white',linewidth=.35,zorder=3)
        ax.set(xlim=(0,1.03),ylim=(0,1.03),xlabel='Baseline rank percentile',ylabel='Knockout rank percentile')
        ax.set_title(METHODS[key][0]+f"\nSpearman = {number(metrics['baselines'][key]['spearman_magnitude'])}",loc='left',fontsize=9,fontweight='bold',color=NAVY)
        clean_axes(ax)
    fig.suptitle(f"{example['name']}  |  {n}/{metrics['candidate_count']} labeled features",x=.06,ha='left',fontweight='bold',color=NAVY)
    fig.tight_layout();save(fig,out,f'ranks_{index}')
    chosen=sorted(example['rows'],key=lambda r:(-abs(r['raw_margin_change']),r['graph_row']))[:10]
    chosen=chosen[::-1];effects=[r['raw_margin_change'] for r in chosen]
    fig,ax=plt.subplots(figsize=(6.6,3.4))
    ax.barh(range(len(chosen)),effects,color=[ORANGE if v>0 else TEAL if v<0 else GRAY for v in effects],height=.65,zorder=3)
    ax.axvline(0,color=NAVY,lw=.7)
    ax.set_yticks(range(len(chosen)),[f"L{r['layer']} / f{r['feature_index']} / p{r['position']}" for r in chosen],fontsize=7)
    for y0,v in enumerate(effects): ax.annotate(f'{v:+.3f}',(v,y0),xytext=(4 if v>=0 else -4,0),textcoords='offset points',ha='left' if v>=0 else 'right',va='center',fontsize=7,color=NAVY)
    lo,hi=ax.get_xlim();span=max(hi-lo,.1);ax.set_xlim(lo-.18*span,hi+.18*span)
    ax.set_xlabel('Margin drop after individual ablation (logits)')
    ax.set_title(f"{example['name']} | largest measured effects",loc='left',color=NAVY,fontweight='bold')
    clean_axes(ax);fig.tight_layout();save(fig,out,f'effects_{index}')

def graph_plot(example,index,out):
    if not example['graph'] or not example['graph'].exists(): return None
    from circuit_tracer.graph import Graph
    g=Graph.from_pt(str(example['graph']));a=g.adjacency_matrix.float().cpu().numpy();nf=len(g.selected_features)
    measured={r['graph_row']:r for r in example['rows']}
    top=sorted(measured,key=lambda i:(-abs(measured[i]['raw_margin_change']),i))[:16]
    extras=[int(i) for i in np.argsort(-abs(a[-1,:nf])) if int(i) not in top][:8]
    features=top+extras
    identities=g.active_features[g.selected_features].tolist();nt=len(g.input_tokens)
    token_start=a.shape[0]-1-nt
    relevance=np.abs(a[features,token_start:token_start+nt]).sum(0)
    tokens=[token_start+int(i) for i in np.argsort(-relevance)[:6] if relevance[i]>0]
    nodes=features+tokens+[a.shape[0]-1]
    levels=sorted({identities[i][0] for i in features});ymap={l:i+1 for i,l in enumerate(levels)}
    groups={}
    for i in features: groups.setdefault(identities[i][0],[]).append(i)
    pos={}
    for layer,indices in groups.items():
        ordered=sorted(indices,key=lambda i:(identities[i][1],i))
        for node,x in zip(ordered,np.linspace(.08,.92,len(ordered)) if len(ordered)>1 else [.5]):pos[node]=(float(x),ymap[layer])
    for node,x in zip(tokens,np.linspace(.08,.92,len(tokens))):pos[node]=(float(x),0)
    pos[nodes[-1]]=(.5,len(levels)+1)
    edges=[]
    for target in features+[nodes[-1]]:
        incoming=[(source,float(a[target,source])) for source in nodes if source!=target and a[target,source]!=0]
        edges.extend((source,target,w) for source,w in sorted(incoming,key=lambda x:-abs(x[1]))[:3])
    fig,ax=plt.subplots(figsize=(9,max(4.5,.52*(len(levels)+2))))
    vmax=max([abs(measured[i]['raw_margin_change']) for i in top] or [1.]) or 1.
    norm=TwoSlopeNorm(vmin=-vmax,vcenter=0,vmax=vmax)
    edge_max=max([abs(w) for _,_,w in edges] or [1.])
    for source,target,w in edges:
        patch=FancyArrowPatch(pos[source],pos[target],arrowstyle='-|>',mutation_scale=7,linewidth=.5+1.6*abs(w)/edge_max,color=NAVY if w>0 else ORANGE,alpha=.3,linestyle='-' if w>0 else '--',connectionstyle='arc3,rad=.07',zorder=1,shrinkA=9,shrinkB=9)
        ax.add_patch(patch)
    tooltips={}
    for node in features:
        layer,p,f=identities[node];row=measured.get(node)
        color=CMAP(norm(row['raw_margin_change'])) if row else GRAY
        ax.scatter(*pos[node],s=165,c=[color],edgecolors=NAVY if row else 'white',linewidth=.55 if row else 1.1,zorder=4,gid=f'node-{node}')
        ax.annotate(f'L{layer}:f{f}\np{p}',pos[node],xytext=(0,10),textcoords='offset points',ha='center',va='bottom',fontsize=6,color=NAVY)
        tooltips[f'node-{node}']=f'Feature {layer}_{f}_{p}; '+(f"measured margin drop {row['raw_margin_change']:+.6f}; baseline margin {row['baseline_margin']:.6f}" if row else 'not measured in this displayed sample')
    for node in tokens:
        ax.scatter(*pos[node],s=125,marker='s',c='#e3e8ee',edgecolors='white',zorder=4)
        p=node-token_start;ax.annotate(f'input p{p}',pos[node],xytext=(0,-14),textcoords='offset points',ha='center',fontsize=7,color=NAVY)
    output=nodes[-1];ax.scatter(*pos[output],s=230,marker='D',c=NAVY,edgecolors='white',zorder=4)
    ax.annotate(f"Target token {example['baseline']['answer_token'].strip()}",pos[output],xytext=(0,12),textcoords='offset points',ha='center',fontsize=9,color=NAVY,fontweight='bold')
    ax.set(xlim=(-.08,1.08),ylim=(-.65,len(levels)+1.8),xticks=[],yticks=[0]+list(ymap.values())+[len(levels)+1],yticklabels=['Input']+[f'L{l}' for l in levels]+['Output'])
    ax.spines[:].set_visible(False);ax.tick_params(left=False)
    ax.set_title(example['name']+' | attribution structure, measured ablation colors',loc='left',fontweight='bold',color=NAVY,pad=17)
    bar=fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=CMAP),ax=ax,shrink=.5,pad=.02)
    bar.set_label('Individual knockout margin drop (logits)',fontsize=8)
    ax.legend(handles=[Patch(color=GRAY,label='Unmeasured'),Patch(color=NAVY,label='Positive edge'),Patch(color=ORANGE,label='Negative edge (dashed)')],loc='lower left',bbox_to_anchor=(0,-.1),ncol=3,frameon=False,fontsize=7)
    fig.tight_layout()
    stem=f'graph_{index}'
    for ext in ['pdf','png','svg']: fig.savefig(out/f'{stem}.{ext}',dpi=240,bbox_inches='tight',facecolor='white')
    plt.close(fig)
    import xml.etree.ElementTree as ET
    ET.register_namespace('', 'http://www.w3.org/2000/svg')
    ET.register_namespace('xlink', 'http://www.w3.org/1999/xlink')
    tree=ET.fromstring((out/f'{stem}.svg').read_text())
    for group in tree.iter():
        if group.attrib.get('id') in tooltips:
            title=ET.Element('{http://www.w3.org/2000/svg}title');title.text=tooltips[group.attrib['id']];group.insert(0,title)
    svg=ET.tostring(tree,encoding='unicode')
    page=f'''<!doctype html><meta charset="utf-8"><title>{html.escape(example['name'])}: knockout graph</title>
<style>body{{font:16px system-ui;background:#edf1f5;color:{NAVY};margin:30px auto;max-width:1100px}}article{{padding:24px;background:white;border-radius:12px}}svg{{width:100%;height:auto}}p{{line-height:1.5}}</style>
<h1>{html.escape(example['name'])}</h1><p>Hover over feature nodes for measured effects. Browser zoom is supported.</p><article>{svg}</article>
<p>Displayed subset: {len(features)} feature nodes, up to three strongest incoming edges per displayed target. Errors and other nodes/edges omitted. Layout is schematic; layer labels are exact. Colors show individual margin changes, not safe joint removability. Edges remain target-logit attributions.</p>'''
    (out/f'{stem}.html').write_text(page)
    return {'features':len(features),'edges':len(edges),'figure':stem}

def table(body,columns):
    return '\\begin{tabular}{'+columns+'}\n\\toprule\n'+'\n'.join(body)+'\n\\bottomrule\n\\end{tabular}\n'

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--runs',nargs='*',type=Path,help='Batch roots or individual label directories')
    ap.add_argument('--out',type=Path,default=ROOT/'artifacts/milestone')
    args=ap.parse_args();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    if (out/'measurements.json').exists():
        previous=read(out/'measurements.json')
        for name in previous.get('generated_files',[]):
            if Path(name).name != name: raise ValueError('Unsafe file in old bundle manifest')
            (out/name).unlink(missing_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.titlesize':10,'axes.labelsize':8,'axes.edgecolor':GRAY,'text.color':NAVY,'axes.labelcolor':NAVY,'xtick.color':NAVY,'ytick.color':NAVY,'pdf.fonttype':42,'ps.fonttype':42,'savefig.facecolor':'white'})
    roots=args.runs if args.runs is not None else [ROOT/'artifacts/first-knockouts/20261110T091101.511533Z-france',ROOT/'artifacts/runs/france-all-features',ROOT/'artifacts/runs/antonyms-milestone']
    candidates=[];issues=[]
    for root in roots:
        root=root.resolve()
        if not root.exists(): issues.append({'path':str(root),'status':'not collected'});continue
        if (root/'labels.jsonl').exists() or (root/'knockouts.jsonl').exists(): candidates.append(root)
        else:
            manifest=read(root/'manifest.json') if (root/'manifest.json').exists() else {}
            for pid,status in manifest.get('prompts',{}).items():
                if status.get('status')!='complete': issues.append({'path':str(root/pid),'status':status.get('status'),'error':status.get('error')})
            candidates.extend(sorted({p.parent for p in root.glob('*/labels.jsonl')}))
    examples={}
    with tempfile.TemporaryDirectory() as d:
        for i,candidate in enumerate(candidates):
            try:
                e=load_example(candidate,Path(d)/str(i))
                previous=examples.get(e['id'])
                quality=lambda x:(len(x['rows']),'alignment_source' in x['metrics'])
                if not previous or quality(e)>quality(previous): examples[e['id']]=e
            except (ValueError,OSError,KeyError,subprocess.CalledProcessError) as exc:
                issues.append({'path':str(candidate),'status':'excluded','error':str(exc)})
    examples=sorted(examples.values(),key=lambda e:e['id'])
    pipeline(out)
    inventory=[r'Example & Features & Labels & Aligned \\',r'\midrule']
    benchmark=[r'Example / baseline & $\rho$ & P@5 & P@10 \\',r'\midrule']
    cost=[r'Example & KO (ms) & Loop (s) & Checked \\',r'\midrule']
    sections=[];snapshot=[]
    for i,e in enumerate(examples,1):
        plots(e,i,out);diagram=graph_plot(e,i,out)
        n=len(e['rows']);total=e['summary']['candidate_universe_size'];aligned='alignment_source' in e['metrics']
        inventory.append(f"{tex(e['name'])} & {total} & {n} & {'yes' if aligned else 'no'} \\")
        for key,m in e['metrics']['baselines'].items():
            at={p['k']:p['overlap_fraction'] for p in m['topk']}
            benchmark.append(f"{tex(e['name'])} / {tex(METHODS[key][0])} & {number(m['spearman_magnitude'])} & {number(at.get(5))} & {number(at.get(10))} \\")
        checked=e['summary'].get('fully_validated_features',n)
        cost.append(f"{tex(e['name'])} & {e['summary']['mean_knockout_seconds']*1000:.1f} & {e['summary']['measurement_loop_seconds']:.2f} & {checked} \\")
        coverage=f"{n} of {total} selected feature nodes have individual knockout labels; {checked} received repeat, independent-patch, and restoration checks."
        sections += [r'\subsection{'+tex(e['name'])+'}',r'\textbf{Exact prompt.} \begin{quote}\ttfamily '+tex(e['prompt']['text']).replace('\n',r'\\ ') +r'\end{quote}',
            'Expected continuation: '+tex(repr(e['prompt']['expected_continuation']))+'. Baseline margin: '+f"{e['baseline']['baseline_margin']:.3f}"+' logits. '+coverage,
            r'\begin{figure*}[t]\centering\includegraphics[width=\textwidth]{ranks_'+str(i)+r'.pdf}\caption{'+tex(e['name'])+': rank agreement within the labeled set. Target-only methods use a different output metric; margin methods, when available, use the fixed-competitor objective. This is a per-prompt diagnostic.}'+r'\end{figure*}',
            r'\begin{figure}[t]\centering\includegraphics[width=\columnwidth]{effects_'+str(i)+r'.pdf}\caption{Largest measured individual effects among labeled nodes. Positive values indicate that removal reduces the answer margin.}'+r'\end{figure}']
        if diagram:
            sections += [r'\begin{figure*}[t]\centering\includegraphics[width=.95\textwidth]{graph_'+str(i)+r'.pdf}\caption{'+tex(e['name'])+': selected attribution edges with nodes colored by measured knockout margin changes. Gray nodes are unmeasured. Only '+str(diagram['features'])+' feature nodes and '+str(diagram['edges'])+' edges are displayed; errors and other nodes/edges are omitted. Edges target the original answer logit. This display subset is not an evaluated circuit.}'+r'\end{figure*}']
        snapshot.append({'prompt':e['prompt'],'summary':e['summary'],'metrics':e['metrics'],'input_hashes':e['hashes'],'graph_display':diagram})
    joint=[]
    for manifest_path in sorted((ROOT/'artifacts/runs').glob('*/manifest.json')):
        manifest=read(manifest_path)
        if manifest.get('contract',{}).get('operation')!='joint-mask': continue
        for pid,state in manifest.get('prompts',{}).items():
            path=manifest_path.parent/pid/'joint-mask/summary.json'
            if state.get('status')!='complete' or not path.exists(): continue
            result=read(path)
            if result.get('status')!='joint_mask_validated' or result.get('all_checks_passed') is not True: continue
            joint.append({'summary':result,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'path':str(path)})
    joint_rows=[r'Kept / candidates & Baseline & Retained & Ratio \\',r'\midrule']
    if not joint: joint_rows.append(r'Not yet measured & -- & -- & -- \\')
    for item in joint:
        j=item['summary']; result=j['results']['top64_kept']
        joint_rows.append(f"{j['keep_count']} / {j['candidate_count']} & {j['baseline_margin']:.3f} & {result['margin']:.3f} & {result['retained_margin_ratio']:.3f} \\")
    prepared=[json.loads(l) for l in (ROOT/'data/prompts/antonyms_milestone.jsonl').read_text().splitlines()]
    complete={e['id'] for e in examples}
    prompt_table=[r'Pair & Token ID & Collection \\',r'\midrule']
    for p in prepared:
        prompt_table.append(f"{tex(p['input_word']+' / '+p['expected_continuation'])} & {p['tokenization']['answer_token_id']} & {'complete' if p['id'] in complete else 'not collected'} \\")
    # Raw strings above provide line breaks explicitly; normalize every generated row.
    def write_table(name,body,cols):
        body=[line.rstrip('\\')+'\\\\' if line.endswith('\\') else line for line in body]
        (out/name).write_text(table(body,cols))
    write_table('coverage.tex',inventory,'lrrl');write_table('rankings.tex',benchmark,'lrrr');write_table('timing.tex',cost,'lrrr');write_table('antonyms.tex',prompt_table,'lrl');write_table('joint.tex',joint_rows,'lrrr')
    nlabels=sum(len(e['rows']) for e in examples);nantonyms=sum(e['prompt']['family']=='antonyms' for e in examples)
    document=r'''\documentclass[10pt,twocolumn]{article}
\usepackage[margin=0.75in]{geometry}
\usepackage[T1]{fontenc}
\usepackage{mathptmx,booktabs,graphicx,amsmath,microtype,xcolor,hyperref}
\definecolor{navy}{HTML}{233B53}
\hypersetup{colorlinks=true,urlcolor=navy,linkcolor=navy}
\setlength{\parskip}{3pt}
\setlength{\tabcolsep}{4pt}
\title{\textbf{Learning to Prune Attribution Graphs}\\\large CS224W Project Milestone}
\author{Arjun Gupte \and Mridul Agarwal \and Sarthak Mangla}
\date{GENERATED_DATE}
\begin{document}\maketitle
\begin{abstract}
We implement a pipeline that pairs Gemma-2-2B attribution graphs with individual feature-ablation measurements. This automatically generated snapshot contains N_EXAMPLES measured prompt examples and N_LABELS labels, including N_ANTONYMS antonym examples. Three antonym candidate inputs are prepared and tokenizer-verified. Pending jobs are not counted as completed data. GNN training and generalization evaluation remain future work.
\end{abstract}
\begin{figure*}[t]\centering\includegraphics[width=\textwidth]{pipeline.pdf}\caption{Project workflow. Extraction and intervention code are implemented; learned pruning is future work. This diagram describes the pipeline, not empirical completion for every dataset.}\end{figure*}
\section{Research objective}
We aim to predict feature-ablation importance from attribution graphs and select smaller circuits that preserve the model's answer behavior. Individual feature effects provide supervision; joint-mask evaluation is needed to test retained-circuit faithfulness.
\section{Implementation and evidence}
The pipeline uses pinned Gemma-2-2B and GemmaScope per-layer transcoders through circuit-tracer. It includes checkpointed batch collection, immutable source/environment references, fixed-competitor labels, and explicit validation coverage. The initial graph budget is 1,024 selected features; error, input, and output nodes provide additional context. This is an exploratory extraction budget, not the final dataset sparsification policy.
\begin{table}[t]\centering\small\input{coverage.tex}\caption{Completed label coverage only. Partial labeled sets are explicit.}\end{table}
\subsection{Measurement contract}
For the expected answer $a$, the strongest baseline alternative $c$ is held fixed. Let $m=z_a-z_c$, and let $m_{-v}$ denote the margin after removing one feature's decoder-direction contribution and recomputing the original downstream model. We retain $d_v=m-m_{-v}$ and the proposed target $y_v=\log(1+|d_v/m|)$. A positive $d_v$ means removal hurts the answer margin. This is an intervention-specific importance label, not ground-truth circuit membership.
Margin attribution includes Gemma's output soft-cap derivative and preserves original candidate identities and internal graph edges. These estimates retain the local graph's frozen-attention/normalization assumptions. The corresponding influence adaptation subtracts signed output rows before absolute normalization. Target-only baseline scores concern a different output metric and are marked by their method names.
\section{Antonym collection status}
\begin{table}[h]\centering\small\input{antonyms.tex}\caption{Prepared primary antonym inputs. Tokenization verification does not imply model correctness. Only completed graph-and-label examples are marked complete.}\end{table}
Examples use the format \texttt{The opposite of "hot" is "}. Alternative valid completions and all screening failures must be recorded. These milestone examples are exploratory; they do not define final train/test splits or task-family quotas.
\section{Joint-mask sanity check}
\begin{table}[h]\centering\small\input{joint.tex}\caption{Joint removal within the selected graph candidates. Margins are logits; ratios can exceed one or be negative. Unselected graph features are removed, while features outside the extracted candidate set remain in the model. No result is shown until runtime checks pass.}\end{table}
\section{Descriptive results}
\begin{table*}[t]\centering\small\input{rankings.tex}\caption{Per-prompt ranking diagnostics on labeled nodes only. $\rho$ is Spearman correlation against absolute measured margin change. P@$k$ is overlap with knockout top-$k$, with graph-row/identity tie breaks. An unavailable statistic is shown as --. Target-only rows are unaligned references; sampled-node results may be selection-biased.}\end{table*}
\begin{table}[t]\centering\small\input{timing.tex}\caption{Measured primary knockout means and measurement-loop wall times. Loop timing includes differing check coverage and writes; it excludes queue, loading, and initial controls. These are not end-to-end collection costs. Checked denotes features with full repeated/independent/restoration validation.}\end{table}
GENERATED_SECTIONS
\section{Limitations and next steps}
The current evidence is prompt-specific, with incomplete coverage where stated. Bfloat16 can quantize small effects to zero. Graphs are approximate, and individual low-impact removals do not establish safe joint removal. We must review GPU alignment checks, complete three antonym graph/label examples, evaluate jointly selected sets, and extend to a grouped multi-prompt pilot before claiming dataset-scale or learned-pruning results. Source hashes and generation metadata accompany this bundle in \texttt{measurements.json}.
\paragraph{References.} Ameisen et al., \emph{Circuit Tracing: Revealing Computational Graphs in Language Models} (2025), \url{https://transformer-circuits.pub/2025/attribution-graphs/methods.html}; Lindsey et al., \emph{On the Biology of a Large Language Model} (2025), \url{https://transformer-circuits.pub/2025/attribution-graphs/biology.html}.
\end{document}
'''
    now=datetime.now(timezone.utc)
    document=document.replace('GENERATED_DATE',now.strftime('%B %d, %Y')).replace('N_EXAMPLES',str(len(examples))).replace('N_LABELS',str(nlabels)).replace('N_ANTONYMS',str(nantonyms)).replace('GENERATED_SECTIONS','\n'.join(sections))
    (out/'main.tex').write_text(document)
    slides = r"""\documentclass[aspectratio=169,10pt]{beamer}
\usepackage[T1]{fontenc}
\usepackage{booktabs,graphicx}
\definecolor{navy}{HTML}{233B53}
\definecolor{teal}{HTML}{248788}
\setbeamercolor{frametitle}{fg=white,bg=navy}
\setbeamercolor{title}{fg=navy}
\setbeamercolor{structure}{fg=teal}
\setbeamertemplate{navigation symbols}{}
\setbeamertemplate{footline}{\hfill\insertframenumber\,/\,\inserttotalframenumber\hspace{12pt}\vspace{6pt}}
\title{Learning to Prune Attribution Graphs}
\subtitle{CS224W milestone: measured prototype and dataset pipeline}
\author{Arjun Gupte \and Mridul Agarwal \and Sarthak Mangla}
\date{GENERATED_DATE}
\begin{document}
\begin{frame}\titlepage\end{frame}
\begin{frame}{From attribution graphs to measured supervision}
\includegraphics[width=\textwidth]{pipeline.pdf}
\vspace{6pt}
\begin{itemize}
\item Gemma-2-2B with pinned GemmaScope transcoders.
\item N_EXAMPLES measured prompt examples; N_LABELS individual feature labels in this snapshot.
\item GNN training remains future work; no learned-pruning improvement claimed.
\end{itemize}
\end{frame}
\begin{frame}{Dataset creation: completed evidence versus prepared inputs}
\begin{columns}[T]
\begin{column}{.51\textwidth}\textbf{Measured examples}\par\small\input{coverage.tex}\end{column}
\begin{column}{.47\textwidth}\textbf{Antonym candidates}\par\small\input{antonyms.tex}\end{column}
\end{columns}
\vspace{14pt}
N_ANTONYMS antonym samples completed. Tokenizer checks do not establish model accuracy. Pending jobs are excluded from measured counts.
\end{frame}
\begin{frame}{How we measure feature importance}
\[d_v=(z_a-z_c)-(z_a-z_c)_{-v},\qquad y_v=\log(1+|d_v/m|)\]
\begin{itemize}
\item Fix the strongest baseline competitor; remove one decoder contribution.
\item Recompute downstream attention, normalization, and MLPs in the original model.
\item Check no-ops, repeats, independent patches, restoration, and hook cleanup.
\item Margin attribution includes the output soft-cap derivative. Target-only scores remain unaligned references.
\end{itemize}
\end{frame}
\begin{frame}{Preliminary ranking diagnostics}
\centering\scriptsize\input{rankings.tex}
\par\vspace{12pt}\normalsize
Within-prompt, labeled-node comparisons only. Selective coverage and differing output objectives limit interpretation. No GNN scores are included.
\end{frame}
GENERATED_FRAMES
\begin{frame}{Joint circuit check and remaining work}
\centering\small\input{joint.tex}
\par\vspace{12pt}\normalsize
\begin{itemize}
\item Review queued GPU outputs and complete three antonym examples.
\item Compare aligned scores and measured effects with explicit coverage.
\item Test joint masks before interpreting selected sets as faithful circuits.
\item Establish a grouped pilot and common dataset schema before scaling.
\end{itemize}
\end{frame}
\end{document}
"""
    frames=[]
    for i,e in enumerate(examples,1):
        frames += [r'\begin{frame}{'+tex(e['name'])+r': measured individual effects}\centering\includegraphics[height=.72\textheight]{effects_'+str(i)+r'.pdf}\end{frame}']
        if snapshot[i-1]['graph_display']:
            frames += [r'\begin{frame}{'+tex(e['name'])+r': attribution graph with knockout colors}\centering\includegraphics[height=.72\textheight]{graph_'+str(i)+r'.pdf}\end{frame}']
    slides=slides.replace('GENERATED_DATE',now.strftime('%B %d, %Y')).replace('N_EXAMPLES',str(len(examples))).replace('N_LABELS',str(nlabels)).replace('N_ANTONYMS',str(nantonyms)).replace('GENERATED_FRAMES','\n'.join(frames))
    (out/'slides.tex').write_text(slides)

    provenance={'generated_utc':now.isoformat(),'generator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'examples':snapshot,'joint_masks':joint,'excluded_or_uncollected':issues,'counts':{'measured_examples':len(examples),'labels':nlabels,'completed_antonyms':nantonyms}}
    (out/'measurements.json').write_text(json.dumps(provenance,indent=2)+'\n')
    (out/'README.txt').write_text('Upload this folder or the adjacent ZIP to Overleaf. Select main.tex for the report or slides.tex for the presentation; use pdfLaTeX. All figures have vector PDF and high-resolution PNG versions. Graph HTML files provide standalone hover details. Source data is not included; measurements.json records exact inputs/hashes. No synthetic experimental results are used. Regenerate after GPU jobs finish with the same command. Check excluded_or_uncollected before submission. Local LaTeX compilation is attempted only when pdflatex is installed.\n')
    compiler=shutil.which('pdflatex')
    if compiler:
        for source in ['main.tex','slides.tex']:
            for _ in range(2): subprocess.run([compiler,'-interaction=nonstopmode','-halt-on-error',source],cwd=out,check=True,capture_output=True)
    provenance['generated_files']=[p.name for p in sorted(out.iterdir()) if p.is_file()]
    (out/'measurements.json').write_text(json.dumps(provenance,indent=2)+'\n')
    archive=out.parent/(out.name+'-overleaf.zip')
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as bundle:
        for file in sorted(out.iterdir()):
            if file.is_file() and file.suffix not in ['.aux','.log','.out']: bundle.write(file,file.name)
    print(json.dumps({'directory':str(out),'overleaf_zip':str(archive),'measured_examples':len(examples),'labels':nlabels,'antonyms':nantonyms,'latex_compiled':bool(compiler),'excluded_or_uncollected':issues},indent=2))

if __name__=='__main__': main()
