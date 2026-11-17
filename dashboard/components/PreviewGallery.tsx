'use client';
import {useState} from 'react';
import {ChevronDown} from 'lucide-react';
import type {Run} from '@/lib/contract';

export default function PreviewGallery({run,onLayers}:{run?:Run;onLayers?:(sample:string,checkpoint:string)=>void}){
 const [checkpoint,setCheckpoint]=useState(''),[selectedPairId,setSelectedPairId]=useState(''),[wipe,setWipe]=useState(false),[position,setPosition]=useState(50);
 const samples=run?.samples||[],checkpoints=Array.from(new Set(samples.map(s=>s.checkpoint)));
 const currentCheckpoint=checkpoints.includes(checkpoint)?checkpoint:checkpoints.at(-1)||'';
 const group=samples.filter(s=>s.checkpoint===currentCheckpoint),sample=group.find(s=>(s.provenance?.sourcePairId||s.id)===selectedPairId)||group[0];
 if(!sample)return <p className="compact-empty">No saved previews yet.</p>;
 const pictures=[['Grayscale input',sample.input],['Model prediction',sample.prediction],['Original color reference',sample.target]];
 return <section className="preview-gallery" aria-label="Checkpoint image comparisons">
  <div className="preview-heading"><h3>Checkpoint previews</h3>{checkpoints.length>1&&<label>Checkpoint<select value={currentCheckpoint} onChange={e=>setCheckpoint(e.target.value)}>{checkpoints.map((c,i)=><option key={c} value={c}>Checkpoint {i + 1}{c===run?.checkpoint?' · run checkpoint':''}</option>)}</select></label>}</div>
  <div className="preview-thumbnails" aria-label="Preview examples">{group.map((s,i)=><button type="button" key={s.id} aria-pressed={s.id===sample.id} onClick={()=>setSelectedPairId(s.provenance?.sourcePairId||s.id)} title={s.id}><img src={s.target} alt="" loading="lazy"/><span>Example {i + 1}</span></button>)}</div>
  <p className="preview-caption">Example {group.indexOf(sample) + 1} of {group.length} · {sample.split} split{sample.provenance ? ` · step ${sample.provenance.step.toLocaleString()}` : ''}</p>
  <div className="preview-triptych">{pictures.map(([label,url])=><figure key={label}><figcaption>{label}</figcaption><a href={url} target="_blank" rel="noreferrer" aria-label={`Open ${sample.id} ${label.toLowerCase()} at full size in a new tab`}><img src={url} alt={`${sample.id}: ${label}`} loading="lazy"/><span>Open full size ↗</span></a></figure>)}</div>
  <div className="preview-controls">{onLayers&&<button type="button" onClick={()=>onLayers(sample.provenance?.sourcePairId||sample.id,currentCheckpoint)}>Follow this example in main view</button>}<button type="button" aria-expanded={wipe} onClick={()=>setWipe(v=>!v)}>{wipe?'Hide':'Show'} prediction / reference slider</button><small>All three images use the same view area. Open an image for its original resolution.</small></div>
  {wipe&&<div className="preview-wipe"><div className="preview-wipe-images"><img src={sample.target} alt={`${sample.id}: original color reference`}/><img className="preview-wipe-prediction" style={{clipPath:`inset(0 ${100-position}% 0 0)`}} src={sample.prediction} alt={`${sample.id}: model prediction, revealed on the left`}/><div className="preview-wipe-line" style={{left:`${position}%`}}/><div className="preview-wipe-labels"><span>Prediction</span><span>Original reference</span></div></div><label>Prediction reveal <output>{position}%</output><input aria-label="Prediction reveal percentage" aria-valuetext={`${position}% prediction revealed from the left`} type="range" min="0" max="100" value={position} onChange={e=>setPosition(Number(e.target.value))}/></label><small>Drag the slider or use arrow keys to compare aligned pixels.</small></div>}
  <details className="run-details preview-details">
   <summary>Example details <ChevronDown size={14}/></summary>
   <dl>
    <div><dt>Example ID</dt><dd>{sample.id}</dd></div>
    {sample.provenance&&<>
     <div><dt>Source pair</dt><dd>{sample.provenance.sourcePairId}</dd></div>
     <div><dt>Selection seed</dt><dd>{sample.provenance.selectionSeed}</dd></div>
     <div><dt>Split version</dt><dd>{sample.provenance.splitVersion}</dd></div>
    </>}
    <div><dt>Dataset</dt><dd>{sample.datasetVersion}</dd></div>
    <div><dt>Checkpoint</dt><dd>{sample.checkpoint}</dd></div>
    {run?.source&&<div><dt>Source</dt><dd>{run.source}</dd></div>}
    {sample.notes&&<div><dt>Notes</dt><dd>{sample.notes}</dd></div>}
   </dl>
  </details>
 </section>;
}
