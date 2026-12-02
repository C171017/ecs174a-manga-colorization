import type {Architecture} from './contract';

export type SceneLayout = {
  labels: readonly {text: string; position: readonly [number, number]}[];
  links: readonly {from: string; to: string; color: string; via?: readonly (readonly [number, number])[]}[];
  stageLabelOffsets?: Readonly<Record<string, readonly [number, number]>>;
};

function resolution(height: string | number) {
  if (typeof height === 'number') return 1;
  return Number(/^H\/(\d+)$/.exec(height)?.[1] ?? 1);
}

export function architectureLayout(architecture: Architecture, columnSpacing = 2.55) {
  const multiscale = architecture.nodes.some(node => resolution(node.shape[0]) > 1);
  const ranks = new Map<string, number>();

  function rank(id: string): number {
    const cached = ranks.get(id);
    if (cached !== undefined) return cached;
    const parents = architecture.edges.filter(edge => edge.to === id && edge.kind !== 'skip');
    const result = parents.length ? Math.max(...parents.map(edge => rank(edge.from))) + 1 : 0;
    ranks.set(id, result);
    return result;
  }

  const maxRank = Math.max(1, ...architecture.nodes.map(node => rank(node.id)));
  const groups = new Map<number, number>();
  const nodes = architecture.nodes.map(node => {
    const column = rank(node.id);
    const row = groups.get(column) ?? 0;
    groups.set(column, row + 1);

    const activation = node.type === 'relu' || (node.type === 'other' && /relu/i.test(node.label));
    const scale = resolution(node.shape[0]);
    const faceSize = multiscale ? 1.8 / Math.pow(scale, .32)
      : node.type === 'conv' && node.kernel != null ? node.kernel * 2 / 3 : 2;
    const channels = Math.log2(node.shape[2] + 1);
    const depth = activation ? .13 : multiscale ? .18 + channels * .14 : Math.min(1.15, .22 + channels * .15);
    const color = node.type === 'input' || node.id === 'repeat' ? '#76b6df'
      : node.type === 'output' || node.id === 'rgb' ? '#efad7b'
      : activation || node.id === 'bridge' ? '#bea5e8'
      : multiscale && node.id.startsWith('dec-') ? '#76c8c1' : '#9acda0';

    return {
      ...node, scale, depth, color, h: faceSize, w: faceSize, z: 0,
      x: node.position?.[0] ?? (column - maxRank / 2) * columnSpacing,
      y: node.position?.[1] ?? row * 3.5,
    };
  });

  return {multiscale, nodes};
}
