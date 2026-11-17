// Public, immutable display artifacts only. No model weights or inference service.
export async function GET(request:Request){
 const u=new URL(request.url),kind=u.pathname.split('/').pop();
 if(kind==='manifest')return Response.redirect(new URL('/layers/manifest.json',u),302);
 const sample=u.searchParams.get('sample')||'shadows-house-page-03',epoch=u.searchParams.get('epoch')||'7';
 if(!/^shadows-house-page-0[1-6]$/.test(sample)||!['7','10'].includes(epoch))return new Response('Unknown capture',{status:400});
 let file='';
 if(kind==='texture'){
  const stage=u.searchParams.get('stage')||'conv1',ch=Number(u.searchParams.get('channel')||0);
  const n=['conv1','relu1','conv2','relu2'].includes(stage)?32:stage==='conv3'?3:['input','output'].includes(stage)?1:0;
  if(!Number.isInteger(ch)||ch<0||ch>=n)return new Response('Invalid channel',{status:400});
  file=`${stage}-${ch}.png`;
 }else if(kind==='image'){
  const role=u.searchParams.get('role')||'reference';if(!['input','reference','output','archived'].includes(role))return new Response('Invalid role',{status:400});file=role+'.png';
 }else if(kind==='pixel'||kind==='patch'){
  if(['x','y'].some(k=>Number(u.searchParams.get(k)||512)!==512))return new Response('Hosted inspection is fixed at 512,512',{status:400});file=kind==='pixel'?'pixel.json':'patch.png';
 }else return new Response('Not found',{status:404});
 return Response.redirect(new URL(`/layers/${sample}/${epoch}/${file}`,u),302);
}
