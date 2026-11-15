'use client';
import {useEffect,useRef} from 'react';
import type {Architecture} from '@/lib/contract';
type V=[number,number,number];
type Point={x:number;y:number};
const boxFaces=[[0,1,2,3],[4,5,6,7],[0,4,7,3],[1,5,6,2],[0,1,5,4],[3,2,6,7]];
const resolution=(height:string|number)=>typeof height==='string'?Number(/^H\/(\d+)$/.exec(height)?.[1]??1):1;
const clamp=(value:number,min:number,max:number)=>Math.max(min,Math.min(max,value));
const maxYaw=Math.PI/6, maxPitch=Math.PI/8;
function contains(face:Point[],x:number,y:number){
 let inside=false;
 for(let i=0,j=face.length-1;i<face.length;j=i++){
  const a=face[i],b=face[j];
  if((a.y>y)!==(b.y>y)&&x<(b.x-a.x)*(y-a.y)/(b.y-a.y)+a.x)inside=!inside;
 }
 return inside;
}
export default function ArchitectureScene({architecture,selected,onSelect}:{architecture:Architecture;selected:string;onSelect:(id:string)=>void}){
 const multiscale=architecture.nodes.some(n=>resolution(n.shape[0])>1);
 const redraw=useRef<() => void>(null);
 const canvas=useRef<HTMLCanvasElement>(null),selection=useRef(selected);
 const callback=useRef(onSelect);
 useEffect(()=>{selection.current=selected;callback.current=onSelect;redraw.current?.();},[selected,onSelect]);
 useEffect(()=>{
 const el=canvas.current!,ctx=el.getContext('2d')!;let width=1,height=1,frame=0,dirty=true;
 let spread=1, fit=1, centerX=0, centerY=0;
 const origin={x:0,y:0};
 const initial={yaw:multiscale?-.15:-.28,pitch:multiscale?.23:.34,zoom:1,x:0,y:0},target={...initial},view={...initial};
 redraw.current=wake;
 const ranks=new Map<string,number>();function rank(id:string):number {if(ranks.has(id))return ranks.get(id)!;const incoming=architecture.edges.filter(e=>e.to===id&&e.kind!=='skip');const r=incoming.length?Math.max(...incoming.map(e=>rank(e.from)))+1:0;ranks.set(id,r);return r;}
 architecture.nodes.forEach(n=>rank(n.id));const maxRank=Math.max(...ranks.values(),1);const groups=new Map<number,number>();
 const nodes=architecture.nodes.map(n=>{
  const r=ranks.get(n.id)!,g=groups.get(r)||0;
  groups.set(r,g+1);
  const thin=n.type==='relu'||(n.type==='other'&&/relu/i.test(n.label));
  const scale=resolution(n.shape[0]);
  const faceSize=multiscale ? 1.8 / Math.pow(scale,.32) : n.type==='conv'&&n.kernel!=null?n.kernel*2/3:2;
  const depth=thin?.13:multiscale?.18+Math.log2(n.shape[2]+1)*.14:Math.min(1.15,.22+Math.log2(n.shape[2]+1)*.15);
  const color=n.type==='input'||n.id==='repeat'?'#76b6df':n.type==='output'||n.id==='rgb'?'#efad7b':
   thin||n.id==='bridge'?'#bea5e8':multiscale&&n.id.startsWith('dec-')?'#76c8c1':'#9acda0';
  return {...n,x:n.position?.[0]??(r-maxRank/2)*2.55,y:n.position?.[1]??g*3.5,z:0,depth,h:faceSize,w:faceSize,scale,color};
 });
 const nodeIndex=new Map(nodes.map((n,i)=>[n.id,i]));
 const vertices=(n:typeof nodes[number]):V[]=>{
  const d=n.depth/2,h=n.h/2,w=n.w/2;
  return [[-d,-h,-w],[d,-h,-w],[d,h,-w],[-d,h,-w],[-d,-h,w],[d,-h,w],[d,h,w],[-d,h,w]]
   .map(([x,y,z])=>[x+n.x*spread,y+n.y,z+n.z]);
 };
 const route=(edge:Architecture['edges'][number]):V[]=>{
  const a=nodes[nodeIndex.get(edge.from)!],b=nodes[nodeIndex.get(edge.to)!];
  return edge.kind==='skip'&&(!multiscale||a.scale===1)?
   [a,b].map(n=>[n.x*spread,n.y-n.h/2-1.15,0]):[];
 };
 function camera([x,y,z]:V,{yaw,pitch}:typeof initial){
  const cy=Math.cos(yaw),sy=Math.sin(yaw),cp=Math.cos(pitch),sp=Math.sin(pitch);
  const xx=x*cy+z*sy,zz=-x*sy+z*cy,yy=y*cp-zz*sp,d=y*sp+zz*cp;
  const s=30/(30+d);
  return {x:xx*s,y:yy*s,d};
 }
 function resize(){
  const r=el.getBoundingClientRect();
  width=r.width;height=r.height;
  if(!width||!height)return;
  origin.x=width/2;origin.y=height/2-6;
  // Widen the spacing between stages on landscape screens without stretching
  // individual tensors. Frame the whole graph, including the routed skips.
  spread=multiscale?Math.min(2.2,Math.max(1,width/Math.max(1,height-120)*.61)):1;
  const points=[...nodes.flatMap(vertices),...architecture.edges.flatMap(route)].map(p=>camera(p,initial));
  const xs=points.map(p=>p.x),ys=points.map(p=>p.y);
  const left=Math.min(...xs),right=Math.max(...xs),top=Math.min(...ys),bottom=Math.max(...ys);
  centerX=(left+right)/2;centerY=(top+bottom)/2;
  fit=Math.max(1,Math.min((width-44)/Math.max(1,right-left),(height-152)/Math.max(1,bottom-top),multiscale?Infinity:82));
  const dpr=Math.min(devicePixelRatio,2);
  el.width=width*dpr;el.height=height*dpr;ctx.setTransform(dpr,0,0,dpr,0,0);
  dirty=true;wake();
 }
 const ro=new ResizeObserver(resize);ro.observe(el);
 let hits:{id:string;x:number;y:number;faces:Point[][];labelY:number}[]=[];
 function project(p:V){const q=camera(p,view),s=fit*view.zoom;return {x:origin.x+(q.x-centerX)*s+view.x,y:origin.y+(q.y-centerY)*s+view.y,d:q.d};}
 function line(points:V[],color:string,dash:number[]=[],weight=1){ctx.beginPath();points.forEach((p,i)=>{const q=project(p);if(i)ctx.lineTo(q.x,q.y);else ctx.moveTo(q.x,q.y);});ctx.strokeStyle=color;ctx.lineWidth=weight;ctx.setLineDash(dash);ctx.stroke();ctx.setLineDash([]);}
 function draw(){ctx.clearRect(0,0,width,height);hits=[];

 const faces:{p:V[];color:string;d:number;active:boolean}[]=[];
 nodes.forEach(n=>{const verts=vertices(n);const active=selection.current===n.id;boxFaces.forEach((f,i)=>{const p=f.map(v=>verts[v]);faces.push({p,color:n.color+(i===4?'dd':i===3?'b5':'66'),d:p.reduce((s,v)=>s+project(v).d,0)/4,active});});const center=project([n.x*spread,n.y,n.z]),corners=verts.map(project);hits.push({id:n.id,x:center.x,y:center.y,faces:boxFaces.map(face=>face.map(i=>corners[i])),labelY:Math.max(...corners.map(c=>c.y))+14});});
 // Clip edges to the projected cuboids; arrowheads follow the actual
 // edge direction when the camera is orbited or the connection is vertical.
 function boundary(hit:typeof hits[number], toward:Point){
  let lo=0,hi=1;
  for(let i=0;i<12;i++){
   const t=(lo+hi)/2,x=hit.x+(toward.x-hit.x)*t,y=hit.y+(toward.y-hit.y)*t;
   if(hit.faces.some(f=>contains(f,x,y)))lo=t;else hi=t;
  }
  return {x:hit.x+(toward.x-hit.x)*hi,y:hit.y+(toward.y-hit.y)*hi};
 }
 for(const edge of architecture.edges){
  const ai=nodeIndex.get(edge.from)!,bi=nodeIndex.get(edge.to)!;
  const a=hits[ai],b=hits[bi],skip=edge.kind==='skip';
  const turns=route(edge).map(project);
  const points=[boundary(a,turns[0]??b),...turns,boundary(b,turns.at(-1)??a)];
  const end=points.at(-1)!,prev=points.at(-2)!,len=Math.hypot(end.x-prev.x,end.y-prev.y);
  if(len<5||(turns.length===0&&(end.x-points[0].x)*(b.x-a.x)+(end.y-points[0].y)*(b.y-a.y)<=0))continue;
 const color=skip?'#8d8d8d':'#d0d0d0';
  ctx.beginPath();points.forEach((p,i)=>i?ctx.lineTo(p.x,p.y):ctx.moveTo(p.x,p.y));
  ctx.strokeStyle=color;ctx.lineWidth=skip?1.6:1.4;ctx.setLineDash(skip?[5,4]:[]);ctx.stroke();ctx.setLineDash([]);
  const dx=(end.x-prev.x)/len,dy=(end.y-prev.y)/len;
  ctx.fillStyle=color;ctx.beginPath();ctx.moveTo(end.x,end.y);
  ctx.lineTo(end.x-6*dx+3*dy,end.y-6*dy-3*dx);
  ctx.lineTo(end.x-6*dx-3*dy,end.y-6*dy+3*dx);ctx.closePath();ctx.fill();
 }
 faces.sort((a,b)=>b.d-a.d).forEach(f=>{ctx.beginPath();f.p.forEach((v,i)=>{const p=project(v);if(i)ctx.lineTo(p.x,p.y);else ctx.moveTo(p.x,p.y);});ctx.closePath();ctx.fillStyle=f.color;ctx.fill();ctx.strokeStyle=f.active?'#fff':'#ffffff52';ctx.lineWidth=f.active?1.8:.8;ctx.stroke();});
 nodes.forEach((n,index)=>{if(n.type==='conv'){for(let i=1;i<Math.min(n.shape[2],7);i++){const x=n.x*spread-n.depth/2+n.depth*i/Math.min(n.shape[2],7);line([[x,n.y-n.h/2,n.z+n.w/2],[x,n.y+n.h/2,n.z+n.w/2]],'#ffffff38');}}
 const {x,y,labelY,faces}=hits[index],active=selection.current===n.id;
 ctx.textAlign='center';ctx.font='600 11px ui-monospace, monospace';ctx.fillStyle=active?'#fff':'#bcbcbc';
 const label=String(index+1).padStart(2,'0');
 const external=multiscale&&n.scale>1&&n.scale<32;
 if(external){
  const columns=faces.flat().map(p=>p.x);
  const left=x<width/2;
  ctx.textAlign=left?'right':'left';
  ctx.fillText(width>=490?`${label} · 1/${n.scale}`:label,left?Math.min(...columns)-6:Math.max(...columns)+6,y+4);
 }else{
  ctx.fillText(multiscale&&n.scale>1&&width>=490?`${label} · 1/${n.scale}`:label,x,labelY);
 }});
 }
 let lastSelected='';
 function wake(){if(!frame)frame=requestAnimationFrame(tick);}
 function tick(){
  frame=0;
  let moving=false;
  for(const k of Object.keys(view) as (keyof typeof view)[]){
   const d=target[k]-view[k];
   if(Math.abs(d)>.0005){view[k]+=d*.18;moving=true;}
   else if(d!==0){view[k]=target[k];dirty=true;}
  }
  if(dirty||moving||lastSelected!==selection.current){draw();dirty=false;lastSelected=selection.current;}
  if(moving)wake();
 }

 const rotate=(yaw:number,pitch:number)=>{
  target.yaw=clamp(target.yaw+yaw,-maxYaw,maxYaw);
  target.pitch=clamp(target.pitch+pitch,-maxPitch,maxPitch);
 };
 const pan=(dx:number,dy:number)=>{
  const limit=Math.max(.5,target.zoom/2);
  // An anchored zoom can pass the pan limits. Let panning return from
  // there without snapping the view to the limit on the first move.
  const shift=(offset:number,delta:number,max:number)=>clamp(offset+delta,Math.min(-max,offset),Math.max(max,offset));
  target.x=shift(target.x,dx,width*limit);
  target.y=shift(target.y,dy,height*limit);
 };
 const canvasPoint=(clientX:number,clientY:number)=>{
  const r=el.getBoundingClientRect();
  return {x:clientX-r.left,y:clientY-r.top};
 };
 const zoomAt=(zoom:number,anchor=origin,from=target,destination=anchor)=>{
  const next=clamp(zoom,.3,4);
  if(next===target.zoom&&anchor.x===destination.x&&anchor.y===destination.y)return;
  const ratio=next/from.zoom;
  // The projected point at the old anchor must land at the destination
  // after scaling. Interpolating pan and zoom together keeps it pinned.
  target.x=destination.x-origin.x-(anchor.x-origin.x-from.x)*ratio;
  target.y=destination.y-origin.y-(anchor.y-origin.y-from.y)*ratio;
  target.zoom=next;
 };
 const pointers=new Map<number,Point>();
 const pinchSample=()=>{
  const [a,b]=pointers.values();
  return {distance:Math.hypot(a.x-b.x,a.y-b.y),center:canvasPoint((a.x+b.x)/2,(a.y+b.y)/2)};
 };
 let down:{button:number}|null=null,moved=0,pinch:ReturnType<typeof pinchSample>|null=null,gestureZoom:number|null=null;
 const pd=(e:PointerEvent)=>{
  el.focus();el.setPointerCapture(e.pointerId);
  pointers.set(e.pointerId,{x:e.clientX,y:e.clientY});
  if(pointers.size===1){down={button:e.button};moved=0;}
  if(pointers.size===2){
   pinch=pinchSample();
   moved=5; // A two-finger gesture should never select a block on release.
  }
 };
 const pm=(e:PointerEvent)=>{
  const prev=pointers.get(e.pointerId);
  if(!prev||!down)return;
  const dx=e.clientX-prev.x,dy=e.clientY-prev.y;
  pointers.set(e.pointerId,{x:e.clientX,y:e.clientY});moved+=Math.abs(dx)+Math.abs(dy);
  if(pointers.size===2){
   const next=pinchSample();
   if(pinch&&pinch.distance>0&&next.distance>0)zoomAt(target.zoom*next.distance/pinch.distance,pinch.center,target,next.center);
   pinch=next;
  }else if(pointers.size===1){
   if(e.shiftKey||down.button!==0)pan(dx,dy);
   else rotate(-dx*.006,dy*.006);
  }
  wake();
 };
 const pu=(e:PointerEvent)=>{pointers.delete(e.pointerId);pinch=pointers.size===2?pinchSample():null;if(moved<5&&down&&e.type!=='pointercancel'){const {x,y}=canvasPoint(e.clientX,e.clientY);const hit=hits.filter(h=>h.faces.some(face=>contains(face,x,y))).sort((a,b)=>Math.hypot(x-a.x,y-a.y)-Math.hypot(x-b.x,y-b.y))[0];if(hit)callback.current(hit.id);}if(!pointers.size)down=null;};
 const wheel=(e:WheelEvent)=>{
  const unit=e.deltaMode,dx=e.deltaX,dy=e.deltaY;
  const pixels=unit===1?16:unit===2?height:1;
  e.preventDefault();
  // Trackpad pinches arrive as Ctrl+wheel in Chromium. Plain wheel events pan.
  if(gestureZoom===null){
   // Use the rendered view so moving the cursor mid-animation re-anchors
   // at the point currently visible under it.
   if(e.ctrlKey)zoomAt(target.zoom*Math.exp(-dy*pixels*.005),canvasPoint(e.clientX,e.clientY),view);
   else pan(-dx*pixels,-dy*pixels);
  }
  wake();
 };
 // WebKit may deliver a native gesture instead of a modified wheel event.
 const gestureStart=(e:Event)=>{if(pointers.size)return;e.preventDefault();gestureZoom=target.zoom;};
 const gestureChange=(e:Event)=>{
  if(gestureZoom===null)return;
  e.preventDefault();
  const {scale,clientX,clientY}=e as Event & {scale:number;clientX:number;clientY:number};
  const anchor=Number.isFinite(clientX)&&Number.isFinite(clientY)?canvasPoint(clientX,clientY):origin;
  if(Number.isFinite(scale)&&scale>0){zoomAt(gestureZoom*scale,anchor,view);wake();}
 };
 const gestureEnd=(e:Event)=>{if(gestureZoom===null)return;e.preventDefault();gestureZoom=null;};
 const menu=(e:Event)=>e.preventDefault();
 const key=(e:KeyboardEvent)=>{
  switch(e.key){
   case 'ArrowLeft': rotate(-.15,0);break;
   case 'ArrowRight': rotate(.15,0);break;
   case 'ArrowUp': rotate(0,-.1);break;
   case 'ArrowDown': rotate(0,.1);break;
   case '+': case '=': zoomAt(target.zoom*1.15);break;
   case '-': zoomAt(target.zoom/1.15);break;
   case '0': Object.assign(target,initial);break;
   default:return;
  }
  e.preventDefault();wake();
 };
 const listeners:[string,EventListener][]=[
  ['pointerdown',pd as EventListener],['pointermove',pm as EventListener],['pointerup',pu as EventListener],
  ['pointercancel',pu as EventListener],['wheel',wheel as EventListener],['gesturestart',gestureStart],
  ['gesturechange',gestureChange],['gestureend',gestureEnd],['contextmenu',menu],['keydown',key as EventListener],
 ];
 listeners.forEach(([type,listener])=>el.addEventListener(type,listener,{passive:false}));
 return()=>{cancelAnimationFrame(frame);ro.disconnect();redraw.current=null;listeners.forEach(([type,listener])=>el.removeEventListener(type,listener));};
 },[architecture,multiscale]);
 return <div className={multiscale?'scene scene-multiscale':'scene'}>
  <canvas ref={canvas} tabIndex={0} aria-label="Interactive 3D architecture. Drag to tilt, scroll or shift-drag to pan, and pinch or Control-scroll to zoom at the pointer. Arrow keys tilt; plus and minus zoom; zero resets. Select stages in the Layers panel or by clicking their shapes."/>
 </div>;
}
