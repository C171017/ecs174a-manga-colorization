import {architectureSchema, type Architecture, type Layer} from './contract';

const shape = (scale: number, channels: number): Layer['shape'] =>
 scale === 1 ? ['H', 'W', channels] : [`H/${scale}`, `W/${scale}`, channels];

// Both encoders use the same decoder. The projection inside each decoder
// stage is the only adapter whose input width changes with the backbone.
function proposal(variant: {
 id: string;
 name: string;
 checkpoint: string;
 channels: readonly number[];
 source: string;
}): Architecture {
 const nodes: Layer[] = [];
 const edges: Architecture['edges'] = [];
 const flow = (from: string, to: string) => edges.push({from, to, kind: 'flow'});
 const skip = (from: string, to: string) => edges.push({from, to, kind: 'skip'});
 const add = (id: string, label: string, type: Layer['type'], scale: number, channels: number,
  position: [number, number], description: string, extra: Partial<Layer> = {}) =>
  nodes.push({id, label, type, shape: shape(scale, channels), position, description, ...extra});

 add('gray', 'Grayscale input', 'input', 1, 1, [-10.5, -5],
  'One grayscale value per pixel. Pad the bottom and right edges to a multiple of 32 as needed, then crop the prediction back to the original height and width. Tensor shapes refer to the padded grid.');
 add('repeat', 'Repeat grayscale', 'other', 1, 3, [-7.8, -5],
  'Copy the same grayscale value into three channels, then apply the encoder checkpoint’s channel normalization. The full-resolution skip uses the grayscale before normalization.', {parameters: 0});
 flow('gray', 'repeat');

 const scales = [2, 4, 8, 16, 32] as const;
 const rows = [-3, -1, 1, 3, 5] as const;
 const columns = [7, 6.2, 5.4, 4.6, 3.3] as const;
 scales.forEach((scale, i) => {
  const id = `enc-${scale}`;
  add(id, `Encoder · 1/${scale}`, 'other', scale, variant.channels[i], [-columns[i], rows[i]],
   `${variant.name} feature tap at stride ${scale}. This block groups the pretrained layers since the previous tap.${scale === 32 ? ' Its spatial features go into the bottleneck, without global pooling or classification.' : ' Its features also feed the decoder at the same resolution.'}`);
  flow(i === 0 ? 'repeat' : `enc-${scales[i - 1]}`, id);
 });

 add('bridge', 'Bottleneck', 'conv', 32, 128, [0, 5],
  'A learned 1×1 projection gives both encoders the same 128-channel starting point for the decoder.',
  {kernel: 1, stride: 1, padding: 0, inChannels: variant.channels[4], bias: true});
 flow('enc-32', 'bridge');

 const decoderWidths = [96, 64, 32, 16, 16];
 const skipWidths = [64, 32, 16, 16, 1];
 const decoderScales = [16, 8, 4, 2, 1] as const;
 decoderScales.forEach((scale, i) => {
  const id = `dec-${scale}`;
  const incoming = i === 0 ? 128 : decoderWidths[i - 1];
  const out = decoderWidths[i], lateral = skipWidths[i];
  const encoderChannels = scale === 1 ? 1 : variant.channels[scales.indexOf(scale)];
  const projection = scale === 1 ? 0 : (encoderChannels + 1) * lateral;
  // Two bias-free 3×3 convolutions, each followed by affine GroupNorm and ReLU.
  const refinement = 9 * (incoming + lateral) * out + 9 * out * out + 4 * out;
  add(id, scale === 1 ? 'Full-size refinement' : `Decoder · 1/${scale}`, 'other', scale, out,
   scale === 1 ? [7.8, -5] : [columns[3 - i], rows[3 - i]],
   `Bilinear upsample ${incoming} channels to the skip’s size. ${scale === 1 ? 'Join the original one-channel grayscale directly' : `Project the ${encoderChannels}-channel encoder skip to ${lateral} channels with a biased 1×1 convolution, then join it`}. The join has ${incoming + lateral} channels. Two padded 3×3 convolutions produce ${out} channels, each followed by 8-group normalization and ReLU.`,
   {parameters: projection + refinement});
  flow(i === 0 ? 'bridge' : `dec-${decoderScales[i - 1]}`, id);
  skip(scale === 1 ? 'gray' : `enc-${scale}`, id);
 });

 add('rgb', 'RGB prediction', 'conv', 1, 3, [10.5, -5],
  'A linear 1×1 convolution predicts R, G, and B for each pixel. Train and score raw predictions; clip only for display.',
  {kernel: 1, stride: 1, padding: 0, inChannels: 16, bias: true});
 flow('dec-1', 'rgb');

 return architectureSchema.parse({
  id: variant.id,
  name: `U-Net · ${variant.name}`,
  createdAt: '2026-11-12T00:00:00.000Z',
  status: 'proposed',
  description: 'Proposed grayscale-to-RGB U-Net. Encoder stages are grouped by feature resolution; decoder stages show their output tensors and list their operations in the inspector. Solid connections carry the main path. Dashed connections carry four encoder skips and the original grayscale image. No training runs yet.',
  loss: 'L1 / absolute RGB error',
  source: `Pretrained encoder: timm ${variant.checkpoint}. Feature taps: ${variant.source}`,
  nodes, edges,
 });
}

export const unetProposals = [
 proposal({
  id: 'unet-mobilenetv3-large-v1', name: 'MobileNetV3-Large',
  checkpoint: 'mobilenetv3_large_100.ra_in1k', channels: [16, 24, 40, 112, 960],
  source: 'https://huggingface.co/timm/mobilenetv3_large_100.ra_in1k',
 }),
 proposal({
  id: 'unet-mobilenetv4-conv-medium-v1', name: 'MobileNetV4 Conv-Medium',
  checkpoint: 'mobilenetv4_conv_medium.e500_r256_in1k', channels: [32, 48, 80, 160, 960],
  source: 'https://huggingface.co/timm/mobilenetv4_conv_medium.e500_r256_in1k',
 }),
];
