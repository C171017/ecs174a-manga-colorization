import type {Run} from './contract';

export const reviewVersion = 'manga-color-v1-gpt-6.2-sol';
export const reviewJudge = 'gpt-6.2-sol';
export const reviewPages = [70, 71, 72, 73, 74, 75].map(n => 'data/train-00036-of-00043.parquet:1:' + n);
const referenceDataset = 'MichaelP84/manga-colorization-dataset@a4f5be088cc1c47460f0bc07cafe8328e4ac8897';
export const components = ['color', 'coverage', 'boundaries', 'ink'] as const;
export type PageRating = {sampleId: string} & Record<typeof components[number], number>;
export type VisualQuality = {score: number; pages: number; benchmark: boolean; version: string};

export function reviewSelection(run: Run) {
  const valid = run.samples.filter(s => s.split === 'validation' && s.datasetVersion === run.datasetVersion && s.checkpoint === run.checkpoint);
  const lookup = new Map(valid.map(s => [s.provenance?.sourcePairId ??
    s.notes?.match(/^(?:Original source |Source pair: )([^;]+);/)?.[1], s]));
  const matched = run.datasetVersion === referenceDataset
    ? reviewPages.flatMap(id => {const sample = lookup.get(id); return sample ? [sample] : [];}) : [];
  return matched.length ? {samples: matched, benchmark: true}
    : {samples: [...valid].sort((a, b) => a.id.localeCompare(b.id)).slice(0, reviewPages.length), benchmark: false};
}

export function qualitySummary(ratings: PageRating[], benchmark: boolean): VisualQuality {
  const total = ratings.reduce((sum, row) => sum + components.reduce((n, key) => n + row[key], 0), 0);
  return {score: Math.round(total / ratings.length), pages: ratings.length, benchmark, version: reviewVersion};
}

const ranks = [
  {min: 0, max: 39, name: 'Green', from: '30965B', to: '69DD82'},
  {min: 40, max: 59, name: 'Blue', from: '337BDD', to: '69BAFF'},
  {min: 60, max: 74, name: 'Purple', from: '904ADB', to: 'C68BFF'},
  {min: 75, max: 89, name: 'Red', from: 'DA3F49', to: 'FF7270'},
  {min: 90, max: 100, name: 'Gold', from: 'EDAF23', to: 'FFDF52'},
];

export function qualityRank(score: number) {
  const rank = ranks.find(r => score <= r.max)!;
  const t = (score - rank.min) / (rank.max - rank.min);
  const color = '#' + [0, 2, 4].map(i => {
    const start = parseInt(rank.from.slice(i, i + 2), 16);
    const end = parseInt(rank.to.slice(i, i + 2), 16);
    return Math.round(start + (end - start) * t).toString(16).padStart(2, '0');
  }).join('');
  return {color, name: rank.name};
}
