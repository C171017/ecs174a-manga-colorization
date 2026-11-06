'use client';

import {useState} from 'react';
import type {CSSProperties} from 'react';
import Link from 'next/link';
import {ArrowLeft, ArrowUpRight, ChevronRight, Download, Search, X} from 'lucide-react';
import catalog from '@/lib/project-settings.json';
import SettingVisual from './SettingVisual';

export type Setting = typeof catalog.settings[number];
const source = 'https://github.com/C171017/ecs174a-final-project/blob/7d25bc208047bf0ae503dabffa55c3ffc5ef328b/docs/manga/Manga%20colorization%20-%20settings%20catalog.md';
const sections = [
  {id:'architecture',category:'Architecture',title:'Architecture',description:'How the network sees and transforms an image.',short:'Shape the network',color:'#5664c0',soft:'#eef0fc',image:'architecture.webp',alt:'A grayscale manga image passes through stacked feature layers and emerges in color.'},
  {id:'data',category:'Data and preprocessing',title:'Data & images',description:'Prepare, crop and organize the images it learns from.',short:'Prepare the images',color:'#227f80',soft:'#e9f5f1',image:'data.webp',alt:'Paired grayscale and colored manga panels with a shared crop frame.'},
  {id:'loss',category:'Loss',title:'Loss & error',description:'Decide how a prediction is compared with its target.',short:'Measure the difference',color:'#b66651',soft:'#fbefea',image:'loss.webp',alt:'Predicted and reference colors compared with a magnifier and color swatches.'},
  {id:'optimization',category:'Optimization and stopping',title:'Learning & training',description:'Set the learning pace and decide when to stop.',short:'Guide the learning',color:'#a27624',soft:'#fcf4e1',image:'optimization.webp',alt:'Steps descend a curved landscape toward a low-error valley.'},
  {id:'hardware',category:'Execution and reproducibility',title:'Hardware & repeatability',description:'Choose the device, precision and reproducibility settings.',short:'Run it consistently',color:'#95609e',soft:'#f5edf7',image:'hardware.webp',alt:'A workstation and graphics chip beside matching patterns and a repeat arrow.'},
  {id:'evaluation',category:'Evaluation, logging and inference',title:'Evaluation & output',description:'Check results, save progress and produce colored images.',short:'Check the results',color:'#638148',soft:'#f0f5e8',image:'evaluation.webp',alt:'Input, predicted and reference manga images with a quality check.'},
  {id:'future',category:'Later architecture experiments',title:'Future experiments',description:'Explore larger models, encoders and skip connections.',short:'Explore what comes next',color:'#3f829e',soft:'#eaf4f9',image:'future.webp',alt:'An encoder-decoder network with U-shaped feature layers and skip connections.'},
];
type Section = typeof sections[number];
const statusLabels: Record<string,string> = {documented_architecture_plan:'Planned',proposed_default:'Proposed',future_extension:'Future',required_unset:'Required',verified_source:'Pinned'};
const fullStatus: Record<string,string> = {documented_architecture_plan:'Documented architecture plan',proposed_default:'Proposed default',future_extension:'Future extension',required_unset:'Required and not yet set',verified_source:'Verified source'};
const names: Record<string,string> = {'optim.name':'Optimizer','loss.kind':'Loss function','data.spatial_mode':'Image size policy','data.revision':'Dataset revision','train.epochs':'Training epochs','model.channels':'Channel widths','model.kernel_sizes':'Kernel sizes','model.hidden_activation':'Hidden activation','model.output_activation':'Output activation','runtime.seed':'Random seed','data.resize_hw':'Resize dimensions','data.crop_hw':'Crop dimensions','eval.track':'Evaluation track','logging.run_name':'Run name'};
const label = (key:string) => names[key] || key.split('.').at(-1)!.split('_').map(word=>word.charAt(0).toUpperCase()+word.slice(1)).join(' ');
const display = (value:Setting['default']) => value === null ? 'Not set' : Array.isArray(value) ? value.join(' · ') : typeof value === 'boolean' ? value ? 'On' : 'Off' : String(value);
const theme = (section:Section):CSSProperties => ({'--section-color':section.color,'--section-soft':section.soft} as CSSProperties);
const count = (section:Section) => catalog.settings.filter(s=>s.category===section.category).length;

function SettingCard({setting:s,section}:{setting:Setting;section:Section}) {
  return <article className="setting-card" style={theme(section)} id={`setting-${s.key}`}>
    <div className="setting-card-top"><h3>{label(s.key)}</h3><span className={`setting-status ${s.status}`} title={fullStatus[s.status]}>{statusLabels[s.status]}</span></div>
    <div className="setting-visual-value"><div className="setting-symbol-wrap"><SettingVisual settingKey={s.key}/></div><strong className={`setting-value ${s.default===null?'unset':''} ${display(s.default).length>20?'long-value':display(s.default).length>12?'compact-value':''}`}>{display(s.default)}</strong></div>
    <p>{s.effect}</p>
    <details className="setting-details"><summary>Details<ChevronRight size={13}/></summary><div><code>{s.key}</code><span className="setting-type">{s.type}</span><b>Choices & constraints</b><p>{s.choices_or_constraints}</p><small>{fullStatus[s.status]} · Training control not connected</small></div></details>
  </article>;
}

export default function SettingsCatalog() {
  const [query,setQuery]=useState(''),[active,setActive]=useState<string|null>(null),[status,setStatus]=useState('all');
  const selected=sections.find(s=>s.id===active);
  const searching=Boolean(query.trim());
  const showSettings=active!==null||searching;
  const matching=catalog.settings.filter(s=>(!selected||s.category===selected.category)&&(status==='all'||s.status===status)&&`${s.key} ${label(s.key)} ${s.category} ${s.effect} ${s.choices_or_constraints} ${display(s.default)} ${fullStatus[s.status]}`.toLowerCase().includes(query.trim().toLowerCase()));
  function choose(id:string|null){setActive(id);setQuery('');setStatus('all');window.scrollTo({top:0,behavior:'instant'});}
  function reset(){setQuery('');setStatus('all');}
  return <main className="visual-settings">
    <div className="settings-wrap">
      <nav className="settings-nav" aria-label="Breadcrumb"><Link href="/" aria-label="Back to Manga Lab"><ArrowLeft size={15}/>Manga Lab</Link>{showSettings&&<><ChevronRight size={12}/><button onClick={()=>choose(null)}>Settings</button></>}</nav>
      <div className="settings-title-row"><div><h1>{selected?selected.title:searching?'Find a setting':active==='all'?'All settings':'Settings'}</h1><p>{selected?selected.description:showSettings?'Reference values for your experiment.':'Choose a part of your experiment.'}</p></div><span className="settings-total">{selected?count(selected):100} settings</span></div>
      {selected&&<div className="section-banner" style={theme(selected)}><img src={`/settings/illustrations/${selected.image}`} alt={selected.alt}/><div><span className="section-dot"/><p>{selected.short}</p><small>{selected.id==='future'?'Future features · not connected to training':'Reference values · not connected to training'}</small></div></div>}
      <div className="settings-tools"><label className="settings-search"><Search size={17}/><input aria-label="Search settings" placeholder={selected?`Search ${selected.title.toLowerCase()}…`:'Search all 100 settings…'} value={query} onChange={e=>setQuery(e.target.value)}/>{query&&<button aria-label="Clear search" onClick={()=>setQuery('')}><X size={15}/></button>}</label>{showSettings?<><select aria-label="Filter by status" value={status} onChange={e=>setStatus(e.target.value)}><option value="all">All statuses</option>{Object.entries(fullStatus).map(([id,text])=><option key={id} value={id}>{text}</option>)}</select><button className="settings-overview-button" onClick={()=>choose(null)}>All sections</button></>:<button className="settings-all-button" onClick={()=>choose('all')}>View all<ChevronRight size={15}/></button>}</div>
      {!showSettings?<div className="section-grid">{sections.map((section,i)=><button className={`section-card ${section.id==='future'?'future-card':''}`} style={theme(section)} key={section.id} onClick={()=>choose(section.id)} aria-label={`${section.title}, ${count(section)} settings`}><div className="section-art"><img src={`/settings/illustrations/${section.image}`} alt={section.alt}/></div><div className="section-card-copy"><div className="section-eyebrow"><span>0{i+1}</span><span>{count(section)} settings</span></div><h2>{section.title}</h2><p>{section.short}</p><span className="section-open"><ChevronRight size={19}/></span></div></button>)}</div>:
      <div className="settings-results"><div className="settings-result-count" aria-live="polite">{matching.length} {matching.length===1?'setting':'settings'}{searching?' found':''}</div>{matching.length===0?<div className="settings-empty"><Search size={25}/><h2>No matching settings</h2><button onClick={reset}>Clear filters</button></div>:sections.filter(section=>matching.some(s=>s.category===section.category)).map(section=><section className="settings-category" key={section.id} style={theme(section)} aria-label={section.title}>{!selected&&<div className="settings-category-heading"><img src={`/settings/illustrations/${section.image}`} alt=""/><div><h2>{section.title}</h2><p>{section.short}</p></div></div>}<div className="setting-grid">{matching.filter(s=>s.category===section.category).map(s=><SettingCard key={s.key} setting={s} section={section}/>)}</div></section>)}</div>}
      <footer className="settings-foot"><span>Reference catalog · training controls not connected</span><details><summary>Source & downloads</summary><div><a href={source} target="_blank" rel="noreferrer">Source document<ArrowUpRight size={12}/></a><a href="/settings/manga-settings-catalog.json" download><Download size={12}/>JSON</a><a href="/settings/catalog.md" download><Download size={12}/>Markdown</a></div></details></footer>
    </div>
  </main>;
}
