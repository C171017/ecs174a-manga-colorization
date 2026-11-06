'use client';
import {useState} from 'react';
import type {Run} from '@/lib/contract';

export default function PreviewGallery({run}:{run?:Run}){
 const [checkpoint,setCheckpoint]=useState(''),[selectedPairId,setSelectedPairId]=useState(''),[wipe,setWipe]=useState(false),[position,setPosition]=useState(50);
 const samples=run?.samples||[],checkpoints=Array.from(new Set(samples.map(s=>s.checkpoint)));
 const currentCheckpoint=checkpoints.includes(checkpoint)?checkpoint:checkpoints.at(-1)||'';
 const group=samples.filter(s=>s.checkpoint===currentCheckpoint),sample=group.find(s=>(s.provenance?.sourcePairId||s.id)===selectedPairId)||group[0];
 if(!sample)return <div className="preview-empty"><h3>Fixed examples will appear here</h3><p>Once the trainer logs predictions, select a validation example to compare its grayscale input, model prediction, and original color reference. No examples have been fabricated.</p></div>;
 const pictures=[['Grayscale input',sample.input],['Model prediction',sample.prediction],['Original color reference',sample.target]];
 return <section className="preview-gallery" aria-label="Checkpoint image comparisons">
  <div className="preview-heading"><div><h3>Checkpoint previews</h3><p>Aligned examples · select a thumbnail to inspect</p></div><label>Checkpoint<select value={currentCheckpoint} onChange={e=>setCheckpoint(e.target.value)}>{checkpoints.map(c=><option key={c} value={c}>{c}</option>)}</select></label></div>
  <div className="preview-thumbnails" aria-label="Preview examples">{group.map(s=><button type="button" key={s.id} aria-pressed={s.id===sample.id} onClick={()=>setSelectedPairId(s.provenance?.sourcePairId||s.id)} title={s.id}><img src={s.target} alt="" loading="lazy"/><span>{s.provenance?.sourcePairId||s.id}</span></button>)}</div>
  <div className="preview-provenance"><strong>{sample.provenance?.sourcePairId||sample.id}</strong>{sample.provenance&&<span>Step {sample.provenance.step.toLocaleString()} · fixed selection seed {sample.provenance.selectionSeed}</span>}{sample.provenance&&<span>Split version: {sample.provenance.splitVersion} · sample {sample.id}</span>}<span>{sample.split} split · dataset {sample.datasetVersion}</span><span>Checkpoint: {sample.checkpoint}</span>{run?.source&&<span>Source: {run.source}</span>}</div>
  <div className="preview-triptych">{pictures.map(([label,url])=><figure key={label}><figcaption>{label}</figcaption><a href={url} target="_blank" rel="noreferrer" aria-label={`Open ${sample.id} ${label.toLowerCase()} at full size in a new tab`}><img src={url} alt={`${sample.id}: ${label}`} loading="lazy"/><span>Open full size ↗</span></a></figure>)}</div>
  <div className="preview-controls"><button type="button" aria-expanded={wipe} onClick={()=>setWipe(v=>!v)}>{wipe?'Hide':'Show'} prediction / reference slider</button><small>All three images use the same view area. Open an image for its original resolution.</small></div>
  {wipe&&<div className="preview-wipe"><div className="preview-wipe-images"><img src={sample.target} alt={`${sample.id}: original color reference`}/><img className="preview-wipe-prediction" style={{clipPath:`inset(0 ${100-position}% 0 0)`}} src={sample.prediction} alt={`${sample.id}: model prediction, revealed on the left`}/><div className="preview-wipe-line" style={{left:`${position}%`}}/><div className="preview-wipe-labels"><span>Prediction</span><span>Original reference</span></div></div><label>Prediction reveal <output>{position}%</output><input aria-label="Prediction reveal percentage" aria-valuetext={`${position}% prediction revealed from the left`} type="range" min="0" max="100" value={position} onChange={e=>setPosition(Number(e.target.value))}/></label><small>Drag the slider or use arrow keys to compare aligned pixels.</small></div>}
  {sample.notes&&<p className="preview-notes">{sample.notes}</p>}
 </section>;
}
