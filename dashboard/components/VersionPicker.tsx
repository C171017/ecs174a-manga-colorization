'use client';

import {memo, useLayoutEffect, useMemo, useRef, useState} from 'react';
import {CheckCircle2} from 'lucide-react';
import type {Architecture, Saved} from '@/lib/contract';
import {architectureLayout} from '@/lib/architecture-layout';
import {branchReason, opportunityScore, opportunityWeights, trainedBaselineId, versionTreeLayout} from '@/lib/version-tree-layout';
import {Popover, PopoverContent, PopoverTrigger} from './ui/popover';

const ArchitectureThumbnail = memo(function ArchitectureThumbnail({architecture}: {architecture: Architecture}) {
  const {nodes} = architectureLayout(architecture);
  const blocks = nodes.map(node => {
    const thickness = .4 + node.depth;
    const bottom = node.y + node.h / 2;
    const top = node.y - node.h / 2;
    return {
      ...node, left: node.x - thickness / 2, right: node.x + thickness / 2, top, bottom,
      offset: node.w * .28,
    };
  });
  const byId = new Map(blocks.map(block => [block.id, block]));
  const left = Math.min(...blocks.map(block => block.left)) - .5;
  const right = Math.max(...blocks.map(block => block.right + block.offset)) + .5;
  const top = Math.min(...blocks.map(block => block.top - block.offset)) - .7;
  const bottom = Math.max(...blocks.map(block => block.bottom)) + .7;

  return (
    <svg className="version-thumbnail" viewBox={`${left} ${top} ${right - left} ${bottom - top}`} aria-hidden="true">
      {architecture.edges.map(({from, to, kind}, index) => {
        const a = byId.get(from);
        const b = byId.get(to);
        if (!a || !b) return null;
        const skip = kind === 'skip';
        const middle = (a.x + b.x) / 2;
        const rise = Math.min(a.top, b.top) - .7;
        return (
          <path key={index}
            d={skip ? `M${a.x},${a.y} Q${middle},${rise} ${b.x},${b.y}`
              : `M${a.x},${a.y} L${b.x},${b.y}`}
            fill="none" stroke={skip ? '#a7bcdd' : '#bfc8d6'} strokeWidth={1}
            strokeDasharray={skip ? '2 2' : undefined} vectorEffect="non-scaling-stroke" />
        );
      })}
      {blocks.map(({id, left, right, top, bottom, offset, color}) => (
        <g key={id} fill={color} strokeLinejoin="round">
          <path d={`M${left},${top} l${offset},-${offset} h${right - left} L${right},${top} Z`} opacity={.95} />
          <path d={`M${right},${top} l${offset},-${offset} v${bottom - top} L${right},${bottom} Z`} opacity={.58} />
          <rect x={left} y={top} width={right - left} height={bottom - top} fillOpacity={.8}
            stroke="#ffffff70" strokeWidth={.6} vectorEffect="non-scaling-stroke" />
        </g>
      ))}
    </svg>
  );
});

function cardTitle(architecture: Architecture) {
  if (architecture.id === 'cnn-3-v1') return '3-conv baseline';
  if (architecture.id === trainedBaselineId) return 'TinyCNN · 3×3 · C16 · Baseline';
  if (architecture.id.startsWith('runpod-tinycnn-') && architecture.name.startsWith('RunPod · ')) {
    return architecture.name.replace('RunPod · ', 'TinyCNN · ').replace(' · identity', '');
  }
  return architecture.name;
}

function nodeTitle(node: {architecture?: Architecture; label: string}) {
  return node.architecture ? cardTitle(node.architecture) : node.label;
}

export default function VersionPicker({architectures, selected, current, onSelect}: {
  architectures: Saved<Architecture>[];
  selected: string;
  current: string;
  onSelect: (id: string) => void;
}) {
  const [availableWidth, setAvailableWidth] = useState(0);
  const {nodes, links, width, height, cardWidth} = useMemo(
    () => versionTreeLayout(architectures, availableWidth), [architectures, availableWidth],
  );
  const branches = links.map(({parent, child, grouped}) => {
    const endY = child.y + child.height;
    const middleY = (parent.y + endY) / 2;
    // The question marks sit closer to the child so they stay apart on shared branches.
    const t = 0.72;
    const x = parent.x + (child.x - parent.x) * t * t * (3 - 2 * t);
    const y = parent.y + (endY - parent.y) * (1.5 * t * (1 - t) + t ** 3);
    return {parent, child, grouped, x, y,
      path: `M ${parent.x} ${parent.y} C ${parent.x} ${middleY}, ${child.x} ${middleY}, ${child.x} ${endY}`};
  });
  const viewport = useRef<HTMLDivElement>(null);
  const rootNode = useRef<HTMLLIElement>(null);

  useLayoutEffect(() => {
    const measure = () => setAvailableWidth(window.innerWidth - 40);
    measure();
    window.addEventListener('resize', measure);
    return () => window.removeEventListener('resize', measure);
  }, []);

  useLayoutEffect(() => {
    const scroll = viewport.current;
    const root = rootNode.current;
    if (!scroll || !availableWidth) return;
    scroll.scrollTop = scroll.scrollHeight;
    scroll.scrollLeft = root ? root.offsetLeft + (root.offsetWidth - scroll.clientWidth) / 2 : 0;
  }, [availableWidth]);

  return (
    <div className="version-tree-viewport" ref={viewport}>
      <div className="version-tree" style={{width, height}}>
        <svg className="version-tree-connectors" width={width} height={height} aria-hidden="true">
          {branches.map(({child, grouped, path}) => (
            <path key={child.key} data-grouped={grouped} data-proposed={Boolean(child.proposal)} d={path} />
          ))}
        </svg>
        <ul className="version-tree-nodes" aria-label="Architecture history">
          {nodes.map(({key, label, architecture: saved, proposal, parentArchitecture, change, x, y, height}) => {
            const parentLabel = parentArchitecture && `${proposal ? 'Planned from' : 'Parent version'}: ${cardTitle(parentArchitecture)}`;
            const relationship = parentLabel && `${parentLabel}.${change ? ' ' + change : ''}`;
            const rating = proposal?.opportunity;
            const breakdown = rating && [
              `Fit ${rating.fit}/5 (${opportunityWeights.fit}%)`,
              `Feasibility ${rating.feasibility}/5 (${opportunityWeights.feasibility}%)`,
              `Evidence ${rating.evidence}/5 (${opportunityWeights.evidence}%)`,
            ].join(' · ');
            const proposalDescription = proposal && [parentLabel, proposal.detail, proposal.rationale,
              breakdown && `Estimated priority. ${breakdown}`].filter(Boolean).join('\n');
            return (
              <li key={key} className="version-tree-node" style={{left: x - cardWidth / 2, top: y, width: cardWidth, height}}
                ref={key === nodes[0]?.key ? rootNode : undefined} aria-description={proposalDescription}>
                {saved ? (
                  <button type="button" className="version-picker-card"
                    aria-pressed={saved.id === selected}
                    aria-description={[relationship, saved.id === current && 'Current project version'].filter(Boolean).join(' ') || undefined}
                    title={[`${saved.name} · ${saved.id} · SHA-256 ${saved._hash.slice(0, 12)}`, relationship].filter(Boolean).join('\n')}
                    onClick={() => onSelect(saved.id)}>
                    <ArchitectureThumbnail architecture={saved} />
                    <span>{cardTitle(saved)}</span>
                    {saved.id === current && <CheckCircle2 size={12} className="version-card-current" aria-hidden="true" />}
                  </button>
                ) : rating ? (
                  <div className="version-proposal-card" title={proposalDescription}>
                    <span>Proposal</span>
                    <strong>{label}</strong>
                    <span className="version-proposal-score">Opportunity {opportunityScore(rating)}/100</span>
                  </div>
                ) : <span className="version-tree-label">{label}</span>}
              </li>
            );
          })}
        </ul>
        {branches.map(({parent, child, x, y}) => {
          const from = nodeTitle(parent);
          const to = nodeTitle(child);
          return (
            <Popover key={child.key}>
              <PopoverTrigger className="version-link-info" data-proposed={Boolean(child.proposal)}
                style={{left: x, top: y}} aria-label={`Why does ${from} branch to ${to}?`}>?</PopoverTrigger>
              <PopoverContent className="version-link-note" aria-label={`${from} to ${to}`}
                side="top" sideOffset={8} collisionPadding={12} hideWhenDetached
                onEscapeKeyDown={event => event.stopPropagation()}>
                <strong>{from} → {to}</strong>
                <p>{branchReason(parent, child)}</p>
              </PopoverContent>
            </Popover>
          );
        })}
      </div>
    </div>
  );
}
