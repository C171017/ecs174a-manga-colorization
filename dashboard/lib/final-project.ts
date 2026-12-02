import {architectureSchema, type Architecture, type Layer} from './contract';
import type {SceneLayout} from './architecture-layout';

export const finalProjectId = 'resnext50-unet-patchgan-notebook-v1';
export const finalProjectFiles = 'https://github.com/C171017/ecs174a-manga-colorization/blob/a0e4472e167ef674ad13e0fd54a09d9aedefa50b/Final_Project';
export const finalProjectNotebook = finalProjectFiles + '/training_GAN.ipynb';

function layer(
 id: string, label: string, type: Layer['type'], scale: number, channels: number,
 position: [number, number], description: string, extra?: Partial<Layer>,
): Layer {
 return {
  id, label, type, shape: scale === 1 ? ['H', 'W', channels] : [`H/${scale}`, `W/${scale}`, channels],
  position, description, ...extra,
 };
}

function flow(nodes: Layer[]): Architecture['edges'] {
 return nodes.slice(1).map((node, index) => ({from: nodes[index].id, to: node.id, kind: 'flow'}));
}

const encoder = [
 layer('gray', 'Grayscale input', 'input', 1, 1, [-11.5, -5.4],
  'One grayscale channel. The notebook shows 1,024 × 1,024 input pages. Its direct skip carries these unnormalized intensities into the last decoder stage.'),
 layer('repeat', 'Repeat and normalize', 'other', 1, 3, [-9, -5.4],
  'Repeat grayscale into three channels and apply the pretrained encoder’s ImageNet mean and standard deviation.', {parameters: 0}),
 layer('enc-2', 'ResNeXt stem', 'conv', 2, 64, [-6.9, -3.2],
  'A 7 × 7 stride-2 convolution, batch normalization and ReLU. The stem output is also a decoder skip.',
  {kernel: 7, stride: 2, padding: 3, inChannels: 3, bias: false, parameters: 9_536}),
 layer('pool', 'Stem max pool', 'pool', 4, 64, [-6.9, -1.25],
  'A 3 × 3 stride-2 max pool reduces the stem features to quarter resolution.', {kernel: 3, stride: 2, padding: 1}),
 layer('enc-4', 'ResNeXt layer 1', 'other', 4, 256, [-5.3, .7],
  'Three ResNeXt bottleneck blocks. The stage expands to 256 channels and passes features to the quarter-resolution decoder.'),
 layer('enc-8', 'ResNeXt layer 2', 'other', 8, 512, [-3.6, 2.65],
  'Four ResNeXt bottleneck blocks. The first block downsamples, and this stage output feeds the matching decoder.'),
 layer('enc-16', 'ResNeXt layer 3', 'other', 16, 1024, [-1.95, 4.6],
  'Six ResNeXt bottleneck blocks. The first block downsamples, and this stage output feeds the matching decoder.'),
 layer('bridge', 'ResNeXt layer 4', 'other', 32, 2048, [0, 6.65],
  'Three ResNeXt bottleneck blocks produce the smallest spatial features. The classifier and global pooling are omitted.'),
];

const decoder = [
 {scale: 16, input: 2048, skip: 1024, output: 256, position: [1.95, 4.6]},
 {scale: 8, input: 256, skip: 512, output: 128, position: [3.6, 2.65]},
 {scale: 4, input: 128, skip: 256, output: 64, position: [5.3, .7]},
 {scale: 2, input: 64, skip: 64, output: 32, position: [6.9, -3.2]},
 {scale: 1, input: 32, skip: 1, output: 32, position: [9, -5.4]},
] as const;

const generatorNodes = [...encoder, ...decoder.map(({scale, input, skip, output, position}) => {
 const parameters = (4 * input + 1) * output + (9 * (skip + 2 * output) + 6) * output;
 return layer(`dec-${scale}`, scale === 1 ? 'Full-resolution decoder' : `Decoder · 1/${scale}`, 'other', scale, output,
  [...position], `A 2 × 2 stride-2 transposed convolution upsamples ${input} channels to ${output}. Concatenate the ${skip}-channel skip, then apply two 3 × 3 convolutions with batch normalization and ReLU.`,
  {parameters});
}), layer('rgb', 'RGB prediction', 'conv', 1, 3, [11.5, -5.4],
 'A 1 × 1 convolution maps 32 channels to RGB. Sigmoid bounds the output to [0, 1].',
 {kernel: 1, stride: 1, padding: 0, inChannels: 32, bias: true})];

export const finalProjectArchitecture = architectureSchema.parse({
 id: finalProjectId,
 name: 'ResNeXt-50 U-Net + PatchGAN',
 createdAt: '2026-12-02T03:04:33.000Z',
 status: 'implemented',
 description: 'Notebook implementation of a ResNeXt-50 32×4d U-Net generator and a conditional 70 × 70 PatchGAN. The generator diagram groups operations by stage and shows its five skip connections.',
 loss: 'Adversarial BCE + 10 × RGB L1 + 5 × Sobel edge loss',
 source: finalProjectNotebook,
 nodes: generatorNodes,
 edges: [
  ...flow(generatorNodes),
  ...decoder.map(({scale}) => ({from: scale === 1 ? 'gray' : `enc-${scale}`, to: `dec-${scale}`, kind: 'skip'})),
 ],
});

export const finalProjectTrialId = 'resnext50-unet-lab-ce64-proposed';
const trialHead = layer('chroma-logits', '64 Lab chroma logits', 'conv', 1, 64, [11.5, -5.4],
 'Predict one unnormalized score per Lab a*/b* bin using a 1 × 1 convolution. Training uses per-pixel cross-entropy. The RGB L1 control uses three sigmoid outputs instead.',
 {kernel: 1, stride: 1, padding: 0, inChannels: 32, bias: true});
const trialNodes = [
 ...generatorNodes.slice(0,-1), trialHead,
 layer('decoded-rgb', 'Decode selected bin to RGB', 'output', 1, 3, [14, -5.4],
  'At evaluation, take the highest-scoring bin per pixel, combine its chroma center with the grayscale input’s Lab lightness, and convert to RGB.'),
];
export const finalProjectTrialArchitecture = architectureSchema.parse({
 ...finalProjectArchitecture,
 id: finalProjectTrialId,
 name: 'ResNeXt-50 · 64-bin loss trial',
 createdAt: '2026-12-02T03:12:01.000Z',
 parentId: finalProjectId,
 status: 'proposed',
 description: 'Compare per-pixel cross-entropy over 64 Lab chroma bins with a direct RGB L1 control using the shared ResNeXt-50 U-Net.',
 loss: '64-class Lab chroma cross-entropy vs. RGB L1',
 source: 'training_color_loss.ipynb · local trial design',
 nodes: trialNodes,
 edges: [
  ...flow(trialNodes), ...finalProjectArchitecture.edges.filter(edge=>edge.kind==='skip'),
  {from: 'gray', to: 'decoded-rgb', kind: 'skip'},
 ],
});

const archivedWidths = [32, 64, 128, 256] as const;
const archivedScales = [1, 2, 4, 8] as const;
const archivedEncoder = archivedWidths.map((channels, index) => {
 const input = archivedWidths[index - 1] ?? 1;
 return layer(`enc-${index+1}`, `Encoder ${index+1}`, 'other', archivedScales[index], channels,
  [-7.8 + index*1.95, -4.6 + index*2.3],
  `Checkpoint tensors show two 3 × 3 convolutions (${input} → ${channels} → ${channels}) and two sets of batch-normalization statistics. Spatial scale follows the inferred U-Net layout.`);
});
const archivedDecoder = [...archivedWidths].reverse().map((channels, index) => {
 const level = 4 - index;
 return layer(`dec-${level}`, `Decoder ${level}`, 'other', archivedScales[level-1], channels,
  [1.95 + index*1.95, 2.3 - index*2.3],
  `A learned 2 × 2 upsampling tensor maps ${channels * 2} channels to ${channels}. The next 3 × 3 convolution accepts ${channels * 2} channels, consistent with concatenating the encoder skip.`);
});
const archivedNodes = [
 layer('gray', 'Grayscale input', 'input', 1, 1, [-10.7, -4.6],
  'The first convolution tensor accepts one input channel.'),
 ...archivedEncoder,
 layer('bridge', 'Bottleneck', 'other', 16, 512, [0, 4.6],
  'Two 3 × 3 convolution tensors map 256 → 512 → 512 channels.'),
 ...archivedDecoder,
 layer('rgb', 'RGB projection', 'conv', 1, 3, [10.7, -4.6],
  'The final 1 × 1 convolution tensor maps 32 channels to three output channels. The checkpoint does not encode the final activation.',
  {kernel: 1, inChannels: 32, bias: true}),
];

export const finalProjectArchivedUnet = architectureSchema.parse({
 ...finalProjectArchitecture,
 id: 'final-project-four-level-unet-checkpoint',
 name: 'Four-level U-Net',
 description: 'Learned tensor dimensions from the earlier U-Net checkpoints. Spatial scales and skip wiring are inferred from matching encoder and decoder widths.',
 loss: null,
 source: 'gan_generator_exp6.pth and matching earlier checkpoint tensor layouts',
 nodes: archivedNodes,
 edges: [
  ...flow(archivedNodes),
  ...archivedDecoder.map((node,index)=>({from: archivedEncoder[3-index].id, to: node.id, kind: 'skip'})),
 ],
});

const patchNodes = [
 layer('gray', 'Grayscale input', 'input', 1, 1, [-12.4, -1.3],
  'The same grayscale conditioning image is used with both real and generated color.'),
 layer('color', 'Reference or generated RGB', 'input', 1, 3, [-12.4, 1.3],
  'During discriminator training, pair the input with real reference RGB or with the detached RGB prediction.'),
 layer('pair', 'Conditioned RGB pair', 'concat', 1, 4, [-9.2, 0],
  'Concatenate grayscale and RGB to obtain four channels.'),
 ...[
  {size: 512, input: 4, output: 64, stride: 2, x: -5.9},
  {size: 256, input: 64, output: 128, stride: 2, x: -2.6},
  {size: 128, input: 128, output: 256, stride: 2, x: .7},
  {size: 127, input: 256, output: 512, stride: 1, x: 4},
  {size: 126, input: 512, output: 1, stride: 1, x: 7.3},
 ].map(({size, input, output, stride, x}, index): Layer => {
  const normalized = index > 0 && index < 4;
  return {
   id: `patch-${index + 1}`, label: index === 4 ? '70 × 70 patch logits' : `PatchGAN convolution ${index + 1}`,
   type: 'conv', shape: [size, size, output], position: [x, 0],
   kernel: 4, stride, padding: 1, inChannels: input, bias: true,
   parameters: (16 * input + 1 + (normalized ? 2 : 0)) * output,
   description: index === 4
    ? 'One real/fake logit for each overlapping 70 × 70 input patch. The grid is 126 × 126 for a 1,024 × 1,024 page. BCEWithLogitsLoss consumes these unbounded logits.'
    : `4 × 4 convolution with stride ${stride} and padding 1${normalized ? ', batch normalization' : ''}, followed by LeakyReLU with slope 0.2. Shapes assume a 1,024 × 1,024 input.`,
  };
 }),
];

export const finalProjectDiscriminator = architectureSchema.parse({
 ...finalProjectArchitecture,
 id: 'resnext50-notebook-patchgan-discriminator',
 name: 'Conditional PatchGAN',
 description: 'Training-only discriminator. The grayscale input and either reference or generated RGB feed a grid of real/fake patch logits.',
 loss: 'Mean of real and generated BCE losses',
 receptiveField: 70,
 nodes: patchNodes,
 edges: [
  {from: 'gray', to: 'pair', kind: 'flow'},
  {from: 'color', to: 'pair', kind: 'flow'},
  ...flow(patchNodes.slice(2)),
 ],
});

const overviewDiscriminator = patchNodes.slice(1).map((node): Layer => {
 if (node.id === 'color') return {
  ...node, label: 'RGB for discriminator', type: 'other', position: [11.5, -13],
  description: 'Use reference RGB for the real pass and generated RGB for the fake pass. The two passes use the same grayscale conditioning image.',
 };
 return {...node, position: [-node.position![0], -13]};
});

export const finalProjectOverview = architectureSchema.parse({
 ...finalProjectArchitecture,
 id: 'final-project-generator-discriminator-overview',
 name: 'Generator + discriminator',
 description: 'The generator and conditional PatchGAN in one training diagram.',
 nodes: [
  ...generatorNodes,
  layer('reference-rgb', 'Reference RGB', 'input', 1, 3, [11.5, -16.2],
   'The original color page supplies RGB for the real discriminator pass.'),
  ...overviewDiscriminator,
 ],
 edges: [
  ...finalProjectArchitecture.edges,
  {from: 'reference-rgb', to: 'color', kind: 'flow'},
  {from: 'rgb', to: 'color', kind: 'flow'},
  ...finalProjectDiscriminator.edges,
 ],
});

export const finalProjectOverviewLayout: SceneLayout = {
 labels: [
  {text: 'PatchGAN discriminator', position: [0, -16.2]},
  {text: 'ResNeXt-50 U-Net generator', position: [0, -5.4]},
 ],
 links: [
  {from: 'gray', to: 'pair', color: '#81bcdf', via: [[-13.4, -5.4], [-13.4, -9.6], [9.2, -9.6]]},
  {from: 'rgb', to: 'color', color: '#efad7b'},
 ],
 stageLabelOffsets: {'reference-rgb': [16, -3], color: [16, -3], pair: [0, -47]},
};

export const finalProjectMetrics = [
 {name: 'Test MAE', value: 0.03858361989462586, definition: 'Mean absolute RGB error'},
 {name: 'Test MSE', value: 0.006551910319980137, definition: 'Mean squared RGB error'},
 {name: 'Test PSNR', value: 21.836320556622155, unit: ' dB', definition: 'Computed from the reported test MSE for RGB in [0, 1]'},
] as const;
