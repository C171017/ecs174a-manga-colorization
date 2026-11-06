import type {ReactNode} from 'react';

/** Every drawing uses a 224 × 96 viewBox. Colors inherit from the setting's section. */
export type VisualSpec = {description:string;drawing:ReactNode};
export function Label({x,y,children,anchor='middle'}:{x:number;y:number;children:ReactNode;anchor?:'start'|'middle'|'end'}) {return <text x={x} y={y} textAnchor={anchor}>{children}</text>;}
export function Arrow({x1,y1,x2,y2,dashed=false}:{x1:number;y1:number;x2:number;y2:number;dashed?:boolean}) {
  const a=Math.atan2(y2-y1,x2-x1),head=5;
  return <g><path d={`M${x1} ${y1}L${x2} ${y2}`} strokeDasharray={dashed?'3 4':undefined}/><path d={`M${x2-head*Math.cos(a-.55)} ${y2-head*Math.sin(a-.55)}L${x2} ${y2}L${x2-head*Math.cos(a+.55)} ${y2-head*Math.sin(a+.55)}`}/></g>;
}
export function Dot({x,y,r=3,muted=false}:{x:number;y:number;r?:number;muted?:boolean}) {return <circle cx={x} cy={y} r={r} className={muted?'sv-soft':'sv-fill'}/>;}
export function Panel({x,y,w,h,children,className='sv-soft',rx=5}:{x:number;y:number;w:number;h:number;children?:ReactNode;className?:string;rx?:number}) {return <g><rect x={x} y={y} width={w} height={h} rx={rx} className={className}/>{children}</g>;}
export function Grid({x,y,cols=4,rows=4,size=11,active=[],gap=2}:{x:number;y:number;cols?:number;rows?:number;size?:number;active?:number[];gap?:number}) {return <g>{Array.from({length:cols*rows},(_,i)=><rect key={i} x={x+(i%cols)*(size+gap)} y={y+Math.floor(i/cols)*(size+gap)} width={size} height={size} rx={1.5} className={active.includes(i)?'sv-strong':'sv-soft'}/>)}</g>;}
export function Stack({x,y,w=28,h=36,count=3}:{x:number;y:number;w?:number;h?:number;count?:number}) {return <g>{Array.from({length:count},(_,i)=><rect key={i} x={x+(count-i-1)*5} y={y-(count-i-1)*5} width={w} height={h} rx={3} className={i===count-1?'sv-soft':'sv-surface'}/>)}</g>;}
export function ImageTile({x,y,w=44,h=46,gray=false}:{x:number;y:number;w?:number;h?:number;gray?:boolean}) {return <g className={gray?'sv-muted':undefined}><rect x={x} y={y} width={w} height={h} rx={4} className="sv-soft"/><circle cx={x+w*.7} cy={y+h*.28} r={w*.075} className="sv-fill"/><path d={`M${x+5} ${y+h-8}L${x+w*.36} ${y+h*.48}L${x+w*.56} ${y+h*.7}L${x+w*.7} ${y+h*.56}L${x+w-5} ${y+h-8}`} className="sv-soft"/></g>;}
export function Axes({x=24,y=74,w=164,h=52}:{x?:number;y?:number;w?:number;h?:number}) {return <path d={`M${x} ${y-h}V${y}H${x+w}`} className="sv-muted"/>;}
export function Chip({x,y,w=48,h=40}:{x:number;y:number;w?:number;h?:number}) {return <g><rect x={x} y={y} width={w} height={h} rx={5} className="sv-soft"/><rect x={x+9} y={y+9} width={w-18} height={h-18} rx={2}/>{[.25,.5,.75].map(n=><g key={n}><path d={`M${x-5} ${y+h*n}h5M${x+w} ${y+h*n}h5M${x+w*n} ${y-5}v5M${x+w*n} ${y+h}v5`}/></g>)}</g>;}
export function DocumentIcon({x,y,w=34,h=44}:{x:number;y:number;w?:number;h?:number}) {return <g><path d={`M${x} ${y}H${x+w-10}L${x+w} ${y+10}V${y+h}H${x}Z`} className="sv-soft"/><path d={`M${x+w-10} ${y}v10h10M${x+7} ${y+20}h${w-14}M${x+7} ${y+28}h${w-14}`}/></g>;}
export function LockIcon({x,y,size=20}:{x:number;y:number;size?:number}) {return <g><rect x={x} y={y+size*.4} width={size} height={size*.65} rx={3} className="sv-surface"/><path d={`M${x+size*.23} ${y+size*.4}v-${size*.18}a${size*.27} ${size*.27} 0 0 1 ${size*.54} 0v${size*.18}`}/><circle cx={x+size*.5} cy={y+size*.72} r={1.4} className="sv-fill"/></g>;}
export function ClockFace({x,y,r=24}:{x:number;y:number;r?:number}) {return <g><circle cx={x} cy={y} r={r} className="sv-soft"/><path d={`M${x} ${y-r+5}v3M${x+r-5} ${y}h-3M${x} ${y+r-5}v-3M${x-r+5} ${y}h3M${x} ${y-r*.55}V${y}l${r*.37} ${r*.2}`}/><Dot x={x} y={y} r={2}/></g>;}
export function StopMark({x,y,size=20}:{x:number;y:number;size?:number}) {return <g><circle cx={x+size/2} cy={y+size/2} r={size*.68} className="sv-surface"/><rect x={x+size*.2} y={y+size*.2} width={size*.6} height={size*.6} rx={2} className="sv-fill"/></g>;}
