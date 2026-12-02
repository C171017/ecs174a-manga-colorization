import type {Architecture, Saved} from './contract';
import {finalProjectId, finalProjectTrialId} from './final-project';

type VersionNode = {
  key: string;
  label: string;
  architecture?: Saved<Architecture>;
  proposal?: Proposal;
  children: VersionNode[];
};

export type PositionedVersion = {
  key: string;
  label: string;
  architecture?: Saved<Architecture>;
  proposal?: Proposal;
  parentArchitecture?: Architecture;
  change?: string;
  x: number;
  y: number;
  width: number;
  height: number;
};

const MAX_CARD_WIDTH = 158;
const MIN_CARD_WIDTH = 102;
const CARD_HEIGHT = 90;
const LABEL_HEIGHT = 28;
const COLUMN_GAP = 28;
const ROW_GAP = 60;
const PADDING = 8;

export const trainedBaselineId = 'runpod-tinycnn-ca23b40f2578e3f9a918'; // Trial A
const colorBinArchitectureId = 'runpod-tinycnn-color-bins-64-v1';
const widerKernelId = 'runpod-tinycnn-b510e57ee212c1e3d5b9'; // Trial B

// The original A/B/C experiment notes and the LeakyReLU run report all use Trial A as the reference.
const archivedTinyCnnVariants = new Map([
  ['runpod-tinycnn-53ba78976733d20f40d9', {
    change: 'Replaces both hidden ReLUs with LeakyReLU (slope 0.01).',
    reason: 'To test whether keeping a small response to negative activations helped, both hidden ReLUs were swapped for LeakyReLU. The rest of the model and training settings stayed fixed.',
  }],
  [widerKernelId, {
    change: 'Widens all three convolution kernels from 3×3 to 5×5.',
    reason: 'The larger kernels expand each prediction’s input neighborhood from 7×7 to 13×13. This tests whether nearby outlines and shading help place color.',
  }],
  ['runpod-tinycnn-6194194d4c2f197300dc', {
    change: 'Doubles the hidden width from 16 to 32 channels.',
    reason: 'Doubling the hidden channels tests whether more learned features help color prediction while keeping the same 7×7 input neighborhood.',
  }],
]);

type OpportunityRatings = {fit: number; feasibility: number; evidence: number};

type Proposal = {
  key: string;
  label: string;
  detail: string;
  parentId?: string;
  opportunity: OpportunityRatings;
  rationale: string;
};

export const opportunityWeights = {fit: 45, feasibility: 35, evidence: 20};

export function opportunityScore({fit, feasibility, evidence}: OpportunityRatings) {
  return (fit * opportunityWeights.fit + feasibility * opportunityWeights.feasibility
    + evidence * opportunityWeights.evidence) / 5;
}

const proposalFamilies: {label: string; proposals: Proposal[]}[] = [
  {label: 'TinyCNN', proposals: [
    {key: 'proposal:cnn-context', label: 'Expand CNN context',
      parentId: widerKernelId,
      detail: 'Build on the 5×5 context experiment by testing a wider receptive field.',
      opportunity: {fit: 2, feasibility: 4, evidence: 3},
      rationale: 'Primarily tests color placement. The earlier 5×5 trial had higher validation MAE than the baseline.'},
    {key: 'proposal:color-bins', label: 'Color-bin classification',
      parentId: trainedBaselineId,
      detail: 'Keep the TinyCNN feature layers and grayscale lightness. Train a new output layer with cross-entropy to predict a distribution over chroma bins for each pixel.',
      opportunity: {fit: 5, feasibility: 4, evidence: 3},
      rationale: 'Compare with L1 and chroma-weighted L1 on the same validation panels. Inspect plausible alternative hues and whether each rendered region holds a consistent color.'},
  ]},
  {label: 'U-Net', proposals: [
    {key: 'proposal:mobilenet-v3', label: 'Refine MobileNetV3 U-Net',
      parentId: 'unet-mobilenetv3-large-v1',
      detail: 'Evaluate and refine the trained MobileNetV3-Large U-Net.',
      opportunity: {fit: 3, feasibility: 4, evidence: 4},
      rationale: 'A trained run is archived. V3 had the lower validation MAE of the two MobileNet runs.'},
    {key: 'proposal:conditional-gan', label: 'L1 vs. L1 + PatchGAN',
      parentId: 'unet-mobilenetv3-large-v1',
      detail: 'Fine-tune two copies of the same MobileNetV3 checkpoint on the same pages for five epochs. Add a conditional 70×70 PatchGAN to one copy.',
      opportunity: {fit: 5, feasibility: 3, evidence: 3},
      rationale: 'Compare both final checkpoints on matched Shadows House panels for color coverage, consistency, ink boundaries, and RGB error.'},
    {key: 'proposal:mobilenet-v4', label: 'Refine MobileNetV4 U-Net',
      parentId: 'unet-mobilenetv4-conv-medium-v1',
      detail: 'Evaluate and refine the trained MobileNetV4 Conv-Medium U-Net.',
      opportunity: {fit: 3, feasibility: 4, evidence: 3},
      rationale: 'A trained run is archived. V4 had the higher validation MAE of the two MobileNet runs.'},
  ]},
  {label: 'Generative', proposals: [
    {key: 'proposal:diffusion', label: 'Conditional diffusion',
      detail: 'Explore generating plausible palettes conditioned on the grayscale panel.',
      opportunity: {fit: 5, feasibility: 1, evidence: 1},
      rationale: 'Directly addresses palette ambiguity, with the most new implementation and evaluation work.'},
  ]},
];

const branchReasons = new Map([
  ['cnn-3-v1', 'Use three small convolutions as a starting point for grayscale-to-RGB reconstruction.'],
  [trainedBaselineId, 'Train a three-layer 3×3 CNN with 16 hidden channels to establish the comparison for later changes in activation, context, and capacity.'],
  ['unet-mobilenetv3-large-v1', 'Pair a pretrained MobileNetV3 encoder with the shared U-Net decoder so its validation results can be compared with the V4 encoder under the same recipe.'],
  ['unet-mobilenetv4-conv-medium-v1', 'Try a pretrained MobileNetV4 encoder with the same decoder and training recipe to measure what changes when the backbone changes.'],
  [finalProjectId, 'Use a pretrained ResNeXt-50 encoder and train a U-Net generator with a conditional PatchGAN, RGB reconstruction loss, and Sobel edge loss.'],
]);

export function branchReason(parent: PositionedVersion, child: PositionedVersion) {
  if (child.proposal) return `${child.proposal.detail} ${child.proposal.rationale}`;
  if (child.key === finalProjectTrialId) return 'Reuse the ResNeXt-50 U-Net and compare two output heads on the same split. The RGB control uses L1. The chroma-bin variant uses cross-entropy and decodes at evaluation.';
  if (child.key === 'unet-mobilenetv3-large-v1-l1-ft-v1') return 'Fine-tune the archived MobileNetV3 checkpoint with RGB L1 for the same number of updates and on the same pages as the PatchGAN arm.';
  if (child.key === 'unet-mobilenetv3-large-v1-patchgan-v1') return 'Fine-tune the archived MobileNetV3 checkpoint with RGB L1 plus a conditional PatchGAN discriminator. Both arms start from the same weights.';
  if (child.key === 'unet-mobilenetv3-large-v1-l1-control-v2') return 'Continue from the saved MobileNetV3 epoch-4 checkpoint with ordinary RGB L1. This is the matched control for chroma weighting.';
  if (child.key === 'unet-mobilenetv3-large-v1-chroma-l1-v1') return 'Continue from the same MobileNetV3 epoch-4 checkpoint and double the weight of colorful target pixels in RGB L1.';
  if (child.key === colorBinArchitectureId) return 'Keep the baseline feature layers and predict 64 Lab chroma bins per pixel. Decode the selected bin using the input lightness.';
  if (parent.key === trainedBaselineId) {
    const variant = archivedTinyCnnVariants.get(child.key);
    if (variant) return variant.reason;
  }
  if (parent.architecture) return 'The saved architecture identifies this parent. The experiment rationale has yet to be documented.';
  return branchReasons.get(child.key) ?? 'This version appears as a separate branch in the project history.';
}

function family(architecture: Architecture) {
  const {id} = architecture;
  if (id === 'cnn-3-v1' || id.startsWith('runpod-tinycnn-')) return 'TinyCNN';
  if (id.startsWith('unet-mobilenet')) return 'U-Net';
  if (id === finalProjectId) return 'Generative';
  return undefined;
}

function rootsFor(architectures: Saved<Architecture>[]) {
  const models = new Map<string, VersionNode>(architectures.map(architecture => [
    architecture.id, {key: architecture.id, label: architecture.name, architecture, children: []},
  ]));
  const parents = new Map<string, string>();
  for (const {id, parentId} of architectures) {
    // Saved parent fields take precedence. Older archives omitted them entirely.
    const parent = parentId === undefined && archivedTinyCnnVariants.has(id) ? trainedBaselineId : parentId;
    if (parent && models.has(parent)) parents.set(id, parent);
  }

  // Legacy imports can contain parent cycles. Break one link per cycle so every model stays selectable.
  const checked = new Set<string>();
  for (const id of models.keys()) {
    const path = new Set<string>();
    let next: string | undefined = id;
    while (next && !checked.has(next)) {
      if (path.has(next)) {
        parents.delete(next);
        break;
      }
      path.add(next);
      next = parents.get(next);
    }
    for (const visited of path) checked.add(visited);
  }

  const roots: VersionNode[] = [];
  for (const model of models.values()) {
    const parentId = parents.get(model.key);
    if (parentId) models.get(parentId)?.children.push(model);
    else roots.push(model);
  }
  // Family labels group branch roots and any proposals without a visible model parent.
  const families = new Map<string, VersionNode[]>();
  const otherRoots: VersionNode[] = [];
  for (const root of roots) {
    const label = root.architecture && family(root.architecture);
    if (label) {
      const siblings = families.get(label) ?? [];
      siblings.push(root);
      families.set(label, siblings);
    } else {
      otherRoots.push(root);
    }
  }

  const branches = proposalFamilies.map(({label, proposals}): VersionNode => {
    const children = families.get(label) ?? [];
    for (const proposal of proposals) {
      if (proposal.key === 'proposal:color-bins' && models.has(colorBinArchitectureId)) continue;
      if (proposal.key === 'proposal:conditional-gan' && models.has('unet-mobilenetv3-large-v1-l1-ft-v1')
        && models.has('unet-mobilenetv3-large-v1-patchgan-v1')) continue;
      const {key, label: title, parentId} = proposal;
      const parent = parentId ? models.get(parentId) : undefined;
      (parent?.children ?? children).push({key, label: title, proposal, children: []});
    }
    return {key: 'family:' + label, label, children};
  });
  return [...branches, ...otherRoots];
}

function countLeaves(node: VersionNode): number {
  return node.children.length ? node.children.reduce((total, child) => total + countLeaves(child), 0) : 1;
}

export function versionTreeLayout(
  architectures: Saved<Architecture>[],
  availableWidth: number,
  expanded: ReadonlySet<string> = new Set(),
) {
  const roots = rootsFor(architectures);
  const leafCount = roots.reduce((total, root) => total + countLeaves(root), 0);
  const availableCardWidth = Math.floor((availableWidth - 2 * PADDING - (leafCount - 1) * COLUMN_GAP) / leafCount);
  const cardWidth = availableWidth
    ? Math.min(MAX_CARD_WIDTH, Math.max(MIN_CARD_WIDTH, availableCardWidth))
    : MAX_CARD_WIDTH;
  const nodes: (PositionedVersion & {depth: number})[] = [];
  const links: {parent: PositionedVersion; child: PositionedVersion; grouped: boolean}[] = [];
  const rowHeights: number[] = [];

  type MeasuredVersion = {
    node: VersionNode;
    width: number;
    height: number;
    children: MeasuredVersion[];
    childWidth: number;
    subtreeWidth: number;
  };

  function measure(node: VersionNode): MeasuredVersion {
    const scale = node.architecture && expanded.has(node.key) ? 3 : 1;
    const width = cardWidth * scale;
    const height = node.architecture || node.proposal ? CARD_HEIGHT * scale : LABEL_HEIGHT;
    const children = node.children.map(measure);
    const childWidth = children.reduce((sum, child) => sum + child.subtreeWidth, 0)
      + Math.max(0, children.length - 1) * COLUMN_GAP;
    return {node, width, height, children, childWidth, subtreeWidth: Math.max(width, childWidth)};
  }

  function place(measured: MeasuredVersion, left: number, depth: number, parentArchitecture?: Architecture) {
    const {node, width, height, children, childWidth, subtreeWidth} = measured;
    const change = parentArchitecture?.id === trainedBaselineId ? archivedTinyCnnVariants.get(node.key)?.change : undefined;
    const placed = {key: node.key, label: node.label, architecture: node.architecture,
      proposal: node.proposal, parentArchitecture, change, depth, width, height, x: left + subtreeWidth / 2, y: 0};
    nodes.push(placed);
    rowHeights[depth] = Math.max(rowHeights[depth] ?? 0, height);

    if (children.length) {
      let childLeft = left + (subtreeWidth - childWidth) / 2;
      const centers = children.map(child => {
        const position = place(child, childLeft, depth + 1, node.architecture);
        childLeft += child.subtreeWidth + COLUMN_GAP;
        links.push({parent: placed, child: position, grouped: !node.architecture});
        return position.x;
      });
      const center = (centers[0] + centers[centers.length - 1]) / 2;
      placed.x = Math.max(left + width / 2, Math.min(left + subtreeWidth - width / 2, center));
    }
    return placed;
  }

  let left = PADDING;
  for (const root of roots.map(measure)) {
    place(root, left, 0);
    left += root.subtreeWidth + COLUMN_GAP;
  }
  const width = left - COLUMN_GAP + PADDING;

  let height = PADDING;
  const rowBottoms = rowHeights.map(rowHeight => {
    const bottom = height;
    height += rowHeight + ROW_GAP;
    return bottom;
  });
  height = Math.max(0, height - ROW_GAP + PADDING);
  for (const node of nodes) {
    node.y = height - rowBottoms[node.depth] - (rowHeights[node.depth] + node.height) / 2;
  }
  return {nodes, links, width, height};
}
