'use client';
import {useCallback,useEffect,useRef,useState} from 'react';
import {ChevronLeft,ChevronRight,Scan,RotateCcw} from 'lucide-react';
import './activation-walkthrough.css';
import type {Architecture} from '@/lib/contract';

export const C32_ARCHITECTURE='runpod-tinycnn-c-v1-00';
export const supportsActivationReplay=(id:string)=>id===C32_ARCHITECTURE||(typeof window!=='undefined'&&['localhost','127.0.0.1'].includes(window.location.hostname))&&(
 id==='unet-mobilenetv3-large-v1'||id==='unet-mobilenetv4-conv-medium-v1');
export type LayerEntry={sample:string;checkpoint:string;requestId?:number};
type Manifest={architectureId:string;inputProvenance:string;revision:string;scales?:{conv1:number;conv2:number};checkpoints:{epoch:number;step:number;sha256:string}[];samples:{id:string;sourceRow:string}[]};
type Pixel={values:Record<string,number[]>};
export const activationStages=[
 {id:'input',label:'Grayscale input',position:'Before Conv 1',channels:1,rf:1},
 {id:'conv1',label:'After Conv 1',position:'Conv 1 → ReLU 1',channels:32,rf:3},
 {id:'relu1',label:'After ReLU 1',position:'ReLU 1 → Conv 2',channels:32,rf:3},
 {id:'conv2',label:'After Conv 2',position:'Conv 2 → ReLU 2',channels:32,rf:5},
 {id:'relu2',label:'After ReLU 2',position:'ReLU 2 → Conv 3',channels:32,rf:5},
 {id:'output',label:'RGB prediction',position:'After Conv 3',channels:3,rf:7},
] as const;
export type SceneActivation={stage:number;images:HTMLImageElement[];loading:boolean;label:string;channelLabel:string;point:{x:number;y:number};focusRequest:number;resetRequest:number};

export function useActivationWalkthrough(architecture:Architecture,enabled:boolean,entry?:LayerEntry,keyboardEnabled=true){
 const unet=architecture.id!==C32_ARCHITECTURE;
 const stages=unet?architecture.nodes.map(n=>({
  id:n.id==='gray'?'input':n.id==='rgb'?'output':n.id,
  label:n.label,
  position:n.shape[0]==='H'?'Full resolution':String(n.shape[0]).replace('H/','Resolution 1/'),
  channels:n.shape[2],rf:undefined,
 })):activationStages;
 const lastStage=stages.length-1;
 const hosted=typeof window!=='undefined'&&!['localhost','127.0.0.1'].includes(window.location.hostname);
 const base=hosted?'/api/layers':'/__layers';
 const [manifest,setManifest]=useState<Manifest|null>(null),[error,setError]=useState('');
 const [sample,setSample]=useState('shadows-house-page-03'),[epoch,setEpoch]=useState(7),[stage,setStage]=useState(0),[channel,setChannel]=useState(0),[rgb,setRgb]=useState(-1),[point,setPoint]=useState({x:512,y:512});
 const [pixel,setPixel]=useState<Pixel|null>(null),[textures,setTextures]=useState<{key:string;images:HTMLImageElement[]}>({key:'',images:[]}),[focusRequest,setFocusRequest]=useState(0),[resetRequest,setResetRequest]=useState(0);
 const cache=useRef(new Map<string,Promise<HTMLImageElement>>());
 const step=useCallback((delta:number)=>setStage(s=>Math.max(0,Math.min(lastStage,s+delta))),[lastStage]);
 useEffect(()=>{
  if(!enabled)return;
  const c=new AbortController();
  const query=unet?'?architecture='+encodeURIComponent(architecture.id):'';
  fetch(`${base}/manifest`+query,{signal:c.signal}).then(r=>{
   if(!r.ok)throw Error('Local activation service is unavailable.');
   return r.json() as Promise<Manifest>;
  }).then(m=>{
   if(m.architectureId!==architecture.id)throw Error('The local activation service needs the U-Net replay update.');
   setManifest(m);
   setEpoch(m.checkpoints[0]?.epoch??7);
  }).catch(e=>{if(e.name!=='AbortError')setError(e.message);});
  return()=>c.abort();
 },[enabled,architecture.id,unet]);
 const ready=manifest?.architectureId===architecture.id&&manifest.checkpoints.length>0;
 useEffect(()=>{if(!entry||!ready||!manifest)return;setSample(manifest.samples.some(s=>s.id===entry.sample)?entry.sample:'shadows-house-page-03');setEpoch(manifest.checkpoints.find(c=>entry.checkpoint===`sha256:${c.sha256}`)?.epoch??manifest.checkpoints[0].epoch);setStage(0);},[entry,manifest,ready]);
 useEffect(()=>{if(!enabled||!ready||!keyboardEnabled)return;const key=(e:KeyboardEvent)=>{
  if(e.defaultPrevented||e.altKey||e.ctrlKey||e.metaKey||e.repeat)return;
  const target=e.target instanceof Element?e.target:null;
  if(target?.closest('input,select,textarea,[contenteditable="true"],[role="dialog"]'))return;
  if(e.key==='ArrowLeft'||e.key==='ArrowRight'){e.preventDefault();step(e.key==='ArrowLeft'?-1:1);}
 };window.addEventListener('keydown',key);return()=>window.removeEventListener('keydown',key);},[enabled,ready,keyboardEnabled,step]);
 const architectureQuery=unet?'&architecture='+encodeURIComponent(architecture.id):'';
 const url=(path:string,extra='',sampleId=sample)=>`${base}/${path}?sample=${sampleId}&epoch=${epoch}${architectureQuery}${extra}`;
 const current=stages[Math.min(stage,lastStage)],output=stage===lastStage,hidden=stage>0&&!output;
 const activeChannel=Math.min(channel,current.channels-1);
 const featureChannels=Array.from({length:Math.min(current.channels,3)},(_,i)=>(activeChannel+i)%current.channels);
 const textureStage=output&&rgb>=0?'conv3':current.id;
 const channels=hidden?featureChannels:output&&rgb>=0?[rgb,...[0,1,2].filter(c=>c!==rgb)]:[0];
 const urls=channels.map(c=>url('texture',`&stage=${textureStage}&channel=${c}`));
 const textureKey=urls.join('|');
 useEffect(()=>{if(!enabled||!ready)return;let cancelled=false;
  const load=(src:string)=>{let pending=cache.current.get(src);if(!pending){pending=new Promise<HTMLImageElement>((resolve,reject)=>{const img=new Image();img.onload=()=>resolve(img);img.onerror=()=>{cache.current.delete(src);reject(Error('A real tensor texture could not load.'));};img.src=src;});cache.current.set(src,pending);}return pending;};
  if(cache.current.size>96)cache.current.clear();
  Promise.all(textureKey.split('|').map(load)).then(images=>{if(!cancelled){setTextures({key:textureKey,images});setError('');}}).catch(e=>{if(!cancelled)setError(e.message);});
  // Warm the selected slice at each stop; arrow navigation then needs no new inference.
  if(!unet)for(const s of activationStages)void load(url('texture',`&stage=${s.id}&channel=${s.channels===32?channel:0}`)).catch(()=>{});
  return()=>{cancelled=true;};
 },[enabled,ready,textureKey,sample,epoch,channel,unet]);
 useEffect(()=>{if(!enabled||!ready)return;const c=new AbortController();setPixel(null);fetch(url('pixel',`&x=${point.x}&y=${point.y}`),{signal:c.signal}).then(r=>{if(!r.ok)throw Error('Pixel capture unavailable');return r.json() as Promise<Pixel>;}).then(setPixel).catch(e=>{if(e.name!=='AbortError')setError(e.message);});return()=>c.abort();},[enabled,ready,sample,epoch,point,architectureQuery]);
 const scene:SceneActivation={stage,images:textures.key===textureKey?textures.images:[],loading:textures.key!==textureKey,label:current.label,channelLabel:hidden?`Channel ${activeChannel+1} / ${current.channels}`:output?(rgb<0?'R + G + B':['R map','G map','B map'][rgb]):'1 grayscale channel',point,focusRequest,resetRequest};
 return {hosted,imageUrl:(id:string)=>`${base}/image?sample=${id}&role=reference`,manifest,error,ready,unet,lastStage,output,sample,setSample,epoch,setEpoch,stage,setStage,channel:activeChannel,setChannel,rgb,setRgb,point,setPoint,pixel,current,hidden,step,url,scene,focus:()=>setFocusRequest(v=>v+1),reset:()=>setResetRequest(v=>v+1)};
}
export type ActivationController=ReturnType<typeof useActivationWalkthrough>;
const fmt=(n?:number)=>n===undefined?'…':n.toFixed(6);
export default function ActivationControls({control:c,detailsOpen,setDetailsOpen}:{control:ActivationController;detailsOpen:boolean;setDetailsOpen:(v:boolean)=>void}){
 const {manifest,current,hidden,pixel,channel,stage}=c;
 const pair=stage<=2?'conv1':'conv2',post=stage<=2?'relu1':'relu2';
 const scale=manifest?.scales?.[pair];
 if(!c.ready)return <section className="activation-transport workspace-glass" aria-label="Activation preview availability">
  <p>{c.error || (manifest?'Add a trained checkpoint to see this model’s activations.':'Checking local checkpoints…')}</p>
 </section>;
 return <section className="activation-transport workspace-glass" aria-label="Main-view inference controls">
  <div className="activation-transport-row">
   <div className="activation-samples" aria-label="Six original Results examples">{(manifest?.samples||Array.from({length:6},(_,i)=>({id:`shadows-house-page-0${i+1}`}))).map((s,i)=><button key={s.id} aria-label={s.id} aria-pressed={s.id===c.sample} onClick={()=>c.setSample(s.id)}><img src={c.url('image','&role=reference',s.id)} alt=""/><span>{i+1}</span></button>)}</div>
   <div className="activation-stepper"><button aria-label="Previous layer" disabled={stage===0} onClick={()=>c.step(-1)}><ChevronLeft size={17}/></button><div role="status" aria-live="polite"><b>{current.label}</b><span>{current.position} · {stage} / {c.lastStage}</span><small>← Previous layer · Next layer →</small></div><button aria-label="Next layer" disabled={c.output} onClick={()=>c.step(1)}><ChevronRight size={17}/></button></div>
   <div className="activation-options"><label>Checkpoint<select aria-label="Activation checkpoint" value={c.epoch} onChange={e=>c.setEpoch(Number(e.target.value))}>{manifest?.checkpoints.map(cp=><option key={cp.epoch} value={cp.epoch}>Epoch {cp.epoch}{!c.unet&&cp.epoch===7?' · best':''}</option>)}</select></label>
    <label>{hidden?'Channel':'Display'}<select aria-label={hidden?'Feature channel':'Output display'} disabled={stage===0} value={hidden?channel:c.rgb} onChange={e=>hidden?c.setChannel(Number(e.target.value)):c.setRgb(Number(e.target.value))}>{hidden?Array.from({length:current.channels},(_,i)=><option key={i} value={i}>{i+1} / {current.channels}</option>):<><option value={-1}>{stage===0?'Grayscale':'RGB composite'}</option><option value={0}>Red map</option><option value={1}>Green map</option><option value={2}>Blue map</option></>}</select></label>
    <button aria-label="Focus moving image" title="Focus image" onClick={c.focus}><Scan size={16}/></button><button aria-label="Fit full network" title="Fit network" onClick={c.reset}><RotateCcw size={16}/></button>
    <button aria-expanded={detailsOpen} aria-controls="activation-pixel-details" onClick={()=>setDetailsOpen(!detailsOpen)}>Inspect pixel</button>
   </div>
  </div>
  {c.error&&<p className="activation-service-error" role="alert">{c.error} Start scripts/serve_layer_walkthrough.py, then refresh.</p>}
  {detailsOpen&&<div className="activation-pixel-details" id="activation-pixel-details">
   <div><h3>Same pixel through every layer</h3>{c.hosted&&<p>Hosted inspection: fixed native pixel (512, 512).</p>}<div className="activation-pick" onClick={e=>{if(c.hosted)return;const r=e.currentTarget.getBoundingClientRect();c.setPoint({x:Math.min(1023,Math.max(0,Math.floor((e.clientX-r.left)/r.width*1024))),y:Math.min(1023,Math.max(0,Math.floor((e.clientY-r.top)/r.height*1024)))});}}><img src={c.url('image','&role=input')} alt="Select a location on the grayscale input"/><i style={{left:`${c.point.x/1024*100}%`,top:`${c.point.y/1024*100}%`}}/></div><div className="activation-coordinates">{(['x','y'] as const).map(axis=><label key={axis}>{axis}<input disabled={c.hosted} type="number" aria-label={`Pixel ${axis}`} min={0} max={1023} value={c.point[axis]} onChange={e=>c.setPoint(p=>({...p,[axis]:Math.max(0,Math.min(1023,Math.round(Number(e.target.value))||0))}))}/></label>)}</div></div>
   <div><h3>{current.label} · raw value</h3><code className="activation-exact-value">{c.output?(pixel?.values.output.map(v=>v.toFixed(5)).join(' / ')||'…'):fmt(pixel?.values[current.id][hidden?channel:0])}</code>{hidden&&!c.unet?<><div className="activation-pair">{[pair,post].map((id,i)=><figure key={id}><img src={c.url('texture',`&stage=${id}&channel=${channel}`)} alt={`${i?'After':'Before'} ReLU, same channel and scale`}/><figcaption>{i?'After':'Before'} ReLU</figcaption></figure>)}</div><code>{fmt(pixel?.values[pair][channel])} → {fmt(pixel?.values[post][channel])}</code><p>ReLU: max(0, x). Fixed scale ±{scale?.toFixed(3)} across both epochs and all samples. Purple = negative, ivory = zero, green = positive.</p><button disabled={!pixel} onClick={()=>{const negative=pixel?.values[pair].findIndex(v=>v<0);if(negative!==undefined&&negative>=0)c.setChannel(negative);}}>Show a negative channel</button></>:<p>{stage===0?'Native grayscale input / 255.':c.output?'Linear R / G / B, unclipped here. RGB image display clips to [0, 1].':'Feature display uses a fixed −1 to +1 color scale. This value is read from the corresponding cell at the stage’s resolution.'}</p>}</div>
   {current.rf!==undefined&&<div><h3>Input receptive field · {current.rf} × {current.rf}</h3><div className="activation-patch"><img src={c.url('patch',`&x=${c.point.x}&y=${c.point.y}`)} alt="Actual 7 by 7 input neighborhood"/><i style={{width:`${current.rf/7*100}%`,height:`${current.rf/7*100}%`}}/></div><p>Convolutions expand context: 3 → 5 → 7. ReLU preserves its receptive field. Image edges use zero padding.</p></div>}
   <div><h3>Original color reference</h3><img className="activation-reference" src={c.url('image','&role=reference')} alt="Original aligned color reference"/><p>{c.sample} · epoch {c.epoch} · step {manifest?.checkpoints.find(cp=>cp.epoch===c.epoch)?.step.toLocaleString()}</p></div>
   <p className="activation-provenance">Exact native source rows, 1024 × 1024 · measured CPU forward pass · display textures reduced. Pixel, channel and scales stay fixed across epochs. No historical gradients. {!c.unet&&' Page 01 matches its native GPU preview within 1/255. The other five archived comparisons are lossy JPEGs.'}</p>
  </div>}
 </section>;
}
