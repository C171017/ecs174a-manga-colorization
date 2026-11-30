import { z } from 'zod';
const id = z.string().min(1).max(100).regex(/^[a-zA-Z0-9_.-]+$/);
const short = z.string().max(2000), maybe = short.nullable().optional();
const dim = z.union([z.number().int().positive(), z.string().min(1).max(30)]);
const shape = z.tuple([dim,dim,z.number().int().positive().max(65536)]);
const ref = z.string().max(2048).refine(v=>/^https:\/\//.test(v)||/^\/api\/assets\?key=[a-f0-9]{64}$/.test(v), 'Use an HTTPS reference or an uploaded asset URL');
export const nodeSchema = z.object({id, label:short, type:z.enum(['input','conv','relu','output','pool','upsample','concat','add','other']), shape, kernel:z.number().int().positive().max(99).nullable().optional(), stride:z.number().int().positive().nullable().optional(), padding:z.number().int().nonnegative().nullable().optional(), inChannels:z.number().int().positive().nullable().optional(), bias:z.boolean().nullable().optional(), parameters:z.number().int().nonnegative().nullable().optional(), description:maybe, position:z.tuple([z.number().finite(),z.number().finite()]).optional()}).strict();
export const architectureSchema = z.object({id, name:z.string().min(1).max(120), createdAt:z.string().datetime(), status:z.enum(['proposed','implemented']), description:short, loss:maybe, receptiveField:z.number().int().positive().nullable().optional(), nodes:z.array(nodeSchema).min(1).max(80), edges:z.array(z.object({from:id,to:id,kind:z.enum(['flow','skip']).default('flow')}).strict()).max(160), source:maybe, parentId:id.nullable().optional(), coreML:maybe}).strict().superRefine((a,c)=>{
 const ids=new Set(a.nodes.map(n=>n.id));
 if(ids.size!==a.nodes.length)c.addIssue({code:'custom',message:'Layer IDs must be unique'});
 const visited=new Set<string>(), visiting=new Set<string>();
 const walk=(s:string):boolean=>{if(visiting.has(s))return false;if(visited.has(s))return true;visiting.add(s);for(const e of a.edges.filter(e=>e.from===s))if(!walk(e.to))return false;visiting.delete(s);visited.add(s);return true;};
 if(a.edges.some(e=>!ids.has(e.from)||!ids.has(e.to)))c.addIssue({code:'custom',message:'Every connection must reference an existing layer'});
 if(a.nodes.some(n=>!walk(n.id)))c.addIssue({code:'custom',message:'Architecture must be a directed acyclic graph'});
});
const checkpointSchema = z.object({
 epoch: z.number().int().positive(),
 step: z.number().int().positive(),
 checkpoint: z.string().regex(/^sha256:[a-f0-9]{64}$/),
}).strict();
export const runSchema=z.object({id,runId:id,architectureId:id,previousSnapshotId:id.nullable().optional(),createdAt:z.string().datetime(),status:z.enum(['proposed','running','completed','failed']),datasetVersion:maybe,splitVersion:maybe,seed:z.number().int().nullable().optional(),imageSize:maybe,cropSize:maybe,hyperparameters:z.record(z.union([z.string().max(500),z.number().finite(),z.boolean(),z.null()])).default({}),hardware:maybe,durationSeconds:z.number().nonnegative().nullable().optional(),cost:z.object({amount:z.number().nonnegative(),currency:z.string().regex(/^[A-Z]{3}$/),basis:z.enum(['measured','estimated'])}).strict().nullable().optional(),checkpoint:maybe,checkpoints:z.array(checkpointSchema).min(1).max(100).optional(),source:maybe,metrics:z.array(z.object({name:short,value:z.number().finite(),definition:short,split:z.enum(['train','validation','test']),datasetVersion:short,checkpoint:short}).strict()).max(40).default([]),history:z.array(z.object({step:z.number().nonnegative(),train:z.number().nonnegative().nullable().optional(),validation:z.number().nonnegative().nullable().optional()}).strict()).max(20000).default([]),samples:z.array(z.object({id, input:ref,prediction:ref,target:ref,datasetVersion:short,split:z.enum(['train','validation','test']),checkpoint:short,notes:maybe,preview:z.boolean().optional(),provenance:z.object({sourcePairId:z.string().min(1).max(200),step:z.number().int().nonnegative(),splitVersion:short,candidateDigest:z.string().regex(/^[a-f0-9]{64}$/),selectionSeed:z.number().int(),imageSha256:z.object({input:z.string().regex(/^[a-f0-9]{64}$/),prediction:z.string().regex(/^[a-f0-9]{64}$/),target:z.string().regex(/^[a-f0-9]{64}$/)}).strict()}).strict().optional()}).strict()).max(100).default([]),coreML:maybe,notes:maybe}).strict().superRefine((run, context) => {
 const issue = (message: string) => context.addIssue({code:'custom', message});
 if (run.status === 'completed' && (!run.datasetVersion || !run.splitVersion || !run.checkpoint)) {
  issue('Completed runs require datasetVersion, splitVersion and checkpoint');
 }
 if (run.history.some((point, index) => index > 0 && point.step <= run.history[index - 1].step)) {
  issue('Loss steps must be strictly increasing');
 }
 const steps = new Map(run.checkpoints?.map(checkpoint => [checkpoint.checkpoint, checkpoint.step]));
 if (run.checkpoints) {
  const historySteps = new Set(run.history.map(point => point.step));
  if (!run.checkpoint || !steps.has(run.checkpoint) || steps.size !== run.checkpoints.length
      || run.checkpoints.some(({epoch, step}, index) => !historySteps.has(step) || (index > 0 &&
          (epoch <= run.checkpoints![index - 1].epoch || step <= run.checkpoints![index - 1].step)))) {
   issue('Epoch checkpoints must be unique, ordered, match recorded steps and include the selected checkpoint');
  }
  if (run.metrics.some(metric => !steps.has(metric.checkpoint) || metric.datasetVersion !== run.datasetVersion)) {
   issue('Epoch metrics must match the run dataset and a recorded checkpoint');
  }
 }
 if (run.samples.some(sample => sample.preview && (!sample.provenance || sample.datasetVersion !== run.datasetVersion
     || sample.provenance.splitVersion !== run.splitVersion || sample.split === 'train'
     || (run.checkpoints ? steps.get(sample.checkpoint) !== sample.provenance.step : sample.checkpoint !== run.checkpoint)))) {
  issue('Fixed previews require held-out dataset, split and checkpoint provenance matching the run');
 }
});
export const bundleSchema=z.object({schemaVersion:z.literal(1),architectures:z.array(architectureSchema).max(50).default([]),runs:z.array(runSchema).max(100).default([]),currentVersionId:id.optional()}).strict();
export type Architecture=z.infer<typeof architectureSchema>;
export type Layer=z.infer<typeof nodeSchema>;
export type Run=z.infer<typeof runSchema>;
export type Bundle=z.infer<typeof bundleSchema>;
export type Saved<T>=T&{_hash:string;_savedAt:string};
export const baseline:Architecture={id:'cnn-3-v1',name:'Three-convolution baseline',createdAt:'2026-11-02T04:30:00.000Z',status:'proposed',description:'A small, spatially preserving CNN that learns grayscale-to-RGB pixel prediction. A learning baseline; no training or validation has happened.',loss:'Pixelwise MSE against the aligned original RGB image',receptiveField:7,source:'Agreed project brief · 2026-11-01',coreML:'Not checked · no trained checkpoint or conversion yet',nodes:[
{id:'input',label:'Grayscale',type:'input',shape:['H','W',1],description:'One intensity value at each pixel. Input and RGB target must be spatially aligned.'},
{id:'conv1',label:'Convolution 01',type:'conv',shape:['H','W',16],kernel:3,stride:1,padding:1,inChannels:1,bias:null,description:'Learns 16 local feature responses from grayscale neighborhoods. Padding preserves height and width.'},
{id:'relu1',label:'ReLU 01',type:'relu',shape:['H','W',16],parameters:0,description:'Applies max(0, x) independently. Adds nonlinearity; no learned parameters.'},
{id:'conv2',label:'Convolution 02',type:'conv',shape:['H','W',16],kernel:3,stride:1,padding:1,inChannels:16,bias:null,description:'Combines the 16 feature channels into 16 new local feature responses.'},
{id:'relu2',label:'ReLU 02',type:'relu',shape:['H','W',16],parameters:0,description:'Keeps positive responses and sets negative responses to zero.'},
{id:'conv3',label:'Convolution 03',type:'conv',shape:['H','W',3],kernel:3,stride:1,padding:1,inChannels:16,bias:null,description:'Predicts three color values per pixel. Output activation and normalization have not been selected.'},
{id:'output',label:'RGB prediction',type:'output',shape:['H','W',3],description:'Continuous RGB predictions. MSE compares these with the aligned color target; backpropagation adjusts convolution weights.'}],edges:[['input','conv1'],['conv1','relu1'],['relu1','conv2'],['conv2','relu2'],['relu2','conv3'],['conv3','output']].map(([from,to])=>({from,to,kind:'flow'}))};
export function parameters(n:Layer){if(n.parameters!=null)return {count:n.parameters,exact:true};if(n.type==='conv'&&n.kernel&&n.inChannels)return {count:n.kernel*n.kernel*n.inChannels*n.shape[2]+(n.bias?n.shape[2]:0),exact:n.bias!=null};return {count:0,exact:['input','output','relu','concat','add','pool','upsample'].includes(n.type)};}
export function totalParameters(a:Architecture){return a.nodes.reduce((v,n)=>{const p=parameters(n);return {count:v.count+p.count,exact:v.exact&&p.exact};},{count:0,exact:true});}
