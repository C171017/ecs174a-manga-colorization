'use client';

import {useState} from 'react';
import Link from 'next/link';
import {ArrowLeft, ArrowUpRight, BookOpen, ChevronDown, Download, Layers3, Search, X} from 'lucide-react';
import catalog from '@/lib/project-settings.json';

type Setting = typeof catalog.settings[number];
const source = 'https://github.com/C171017/ecs174a-final-project/blob/7d25bc208047bf0ae503dabffa55c3ffc5ef328b/docs/manga/Manga%20colorization%20-%20settings%20catalog.md';
const categories = Array.from(new Set(catalog.settings.map(s => s.category)));
const statusLabels: Record<string,string> = {documented_architecture_plan:'Documented plan',proposed_default:'Proposed default',future_extension:'Future extension',required_unset:'Required · unset',verified_source:'Verified source'};
const essentials = ['model.channels','model.kernel_sizes','model.hidden_activation','model.output_activation','data.spatial_mode','data.batch_size','loss.kind','optim.name','optim.learning_rate','train.epochs','data.revision','data.split_manifest'];
const names: Record<string,string> = {'optim.name':'Optimizer','loss.kind':'Loss function','data.spatial_mode':'Input size policy','data.revision':'Dataset revision','train.epochs':'Training epochs','model.channels':'Channel widths'};
const label = (key:string) => names[key] || key.split('.').at(-1)!.split('_').map(word=>word.charAt(0).toUpperCase()+word.slice(1)).join(' ');
const display = (value:Setting['default']) => value === null ? 'Not set / inactive' : typeof value === 'string' ? value : JSON.stringify(value);

function SettingCard({setting:s, compact=false}:{setting:Setting;compact?:boolean}) {
  return <article className={`setting-card ${compact?'compact':''}`} id={`setting-${s.key}`}>
    <div className="setting-card-top"><h3>{label(s.key)}</h3><span className={`setting-status ${s.status}`}>{statusLabels[s.status]}</span></div>
    <code className="setting-key">{s.key}</code>
    <div className="setting-default"><span>{s.status==='required_unset'?'REQUIRED VALUE':'CATALOG VALUE'}</span><strong>{display(s.default)}</strong><small>{s.type}</small></div>
    <p>{s.effect}</p>
    <div className="setting-constraints"><b>Choices & constraints</b><span>{s.choices_or_constraints}</span></div>
  </article>;
}

export default function SettingsCatalog() {
  const [query,setQuery]=useState(''),[category,setCategory]=useState('all'),[status,setStatus]=useState('all'),[view,setView]=useState<'essentials'|'all'>('essentials');
  const [expanded,setExpanded]=useState<string[]>([categories[0]]),[collapsedMatches,setCollapsedMatches]=useState<string[]>([]);
  const filtering=Boolean(query.trim())||category!=='all'||status!=='all';
  const matching=catalog.settings.filter(s=>(category==='all'||s.category===category)&&(status==='all'||s.status===status)&&`${s.key} ${s.category} ${s.effect} ${s.choices_or_constraints} ${display(s.default)} ${statusLabels[s.status]}`.toLowerCase().includes(query.trim().toLowerCase()));
  const showAll=view==='all'||filtering;
  function reset(){setQuery('');setCategory('all');setStatus('all');setCollapsedMatches([]);}
  return <main>
    <header className="topbar"><Link className="brand catalog-brand" href="/"><span className="brand-mark"><Layers3 size={20}/></span><b>Manga Lab</b><span className="course">ECS 174A</span></Link><Link className="button" href="/"><ArrowLeft size={15}/>Back to lab</Link></header>
    <div className="catalog-shell">
      <nav className="catalog-breadcrumb" aria-label="Breadcrumb"><Link href="/">Manga Lab</Link><span>/</span><span aria-current="page">Settings catalog</span></nav>
      <div className="catalog-heading"><div><span className="tiny-label">EXPERIMENT REFERENCE</span><h1>Settings catalog<span>100</span></h1><p>Understand every choice behind your manga colorization experiments.</p></div><div className="catalog-downloads"><a className="button" href="/settings/manga-settings-catalog.json" download><Download size={14}/>JSON</a><a className="button" href="/settings/catalog.md" download><Download size={14}/>Markdown</a></div></div>
      <div className="catalog-note"><BookOpen size={19}/><div><b>A reference for your next experiment</b><p>Values below are documented plans or proposed defaults, not active training settings. Training controls are not connected yet; future extensions require implementation. Saved runs keep their own configuration.</p></div></div>
      <div className="catalog-summary"><span><b>1 → 16 → 16 → 3</b>Planned channels</span><span><b>3 convolutions</b>Derived from the channel list</span><span><b>7 categories</b>From architecture to inference</span><a href={source} target="_blank" rel="noreferrer">Source · 7d25bc2<ArrowUpRight size={13}/></a></div>
      <div className="catalog-toolbar"><div className="catalog-search"><Search size={16}/><input aria-label="Search settings" placeholder="Search settings, values, or explanations…" value={query} onChange={e=>{setQuery(e.target.value);setCollapsedMatches([]);}}/>{query&&<button aria-label="Clear search" onClick={()=>setQuery('')}><X size={14}/></button>}</div><select aria-label="Filter by category" value={category} onChange={e=>{setCategory(e.target.value);setCollapsedMatches([]);}}><option value="all">All categories</option>{categories.map(c=><option key={c}>{c}</option>)}</select><select aria-label="Filter by status" value={status} onChange={e=>{setStatus(e.target.value);setCollapsedMatches([]);}}><option value="all">All statuses</option>{Object.entries(statusLabels).map(([id,name])=><option value={id} key={id}>{name}</option>)}</select></div>
      <div className="catalog-viewbar"><div className="catalog-tabs" aria-label="Catalog view"><button className={!showAll?'active':''} aria-pressed={!showAll} onClick={()=>{reset();setView('essentials');}}>Start here<span>12</span></button><button className={showAll?'active':''} aria-pressed={showAll} onClick={()=>setView('all')}>All settings<span>{catalog.settings.length}</span></button></div><span aria-live="polite">{filtering?`${matching.length} of 100 settings`:showAll?'Browse all 100 settings':'The first decisions to review'}</span></div>
      {!showAll?<><div className="catalog-section-intro"><h2>Start with the essentials</h2><p>Review the baseline and training budget, then explore the full catalog. Convolution count follows the channel list; it is not a separate setting.</p></div><div className="catalog-essentials">{essentials.map(key=><SettingCard key={key} setting={catalog.settings.find(s=>s.key===key)!} compact/>)}</div><button className="catalog-browse button" onClick={()=>setView('all')}>Explore all 100 settings<ArrowUpRight size={15}/></button></>:
      <div className="catalog-groups">{matching.length===0?<div className="catalog-empty"><Search size={26}/><h2>No matching settings</h2><p>Try a setting name such as learning rate, channels, or checkpoint.</p><button onClick={reset}>Clear filters</button></div>:categories.map(c=>{
        const items=matching.filter(s=>s.category===c);if(!items.length)return null;
        const open=filtering?!collapsedMatches.includes(c):expanded.includes(c),id=`category-${categories.indexOf(c)}`;
        return <section className="catalog-group" key={c}><button className="catalog-group-toggle" aria-expanded={open} aria-controls={id} onClick={()=>filtering?setCollapsedMatches(prev=>open?[...prev,c]:prev.filter(v=>v!==c)):setExpanded(prev=>open?prev.filter(v=>v!==c):[...prev,c])}><span>{c}<small>{items.length} {items.length===1?'setting':'settings'}</small></span><ChevronDown size={18} className={open?'open':''}/></button>{open&&<div id={id} className="catalog-group-items">{items.map(s=><SettingCard key={s.key} setting={s}/>)}</div>}</section>;
      })}</div>}
      <footer className="catalog-footer"><span>Catalog prepared November 5, 2026 · 100 settings · source 7d25bc2</span><a href={source} target="_blank" rel="noreferrer">Read the source document<ArrowUpRight size={12}/></a></footer>
    </div>
  </main>;
}
