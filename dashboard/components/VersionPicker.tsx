'use client';

import {memo, useEffect, useRef} from 'react';
import type {Architecture} from '@/lib/contract';
import {architectureLayout} from '@/lib/architecture-layout';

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
  if (architecture.id.startsWith('runpod-tinycnn-') && architecture.name.startsWith('RunPod · ')) {
    return architecture.name.replace('RunPod · ', 'TinyCNN · ').replace(' · identity', '');
  }
  return architecture.name;
}

export default function VersionPicker({architectures, selected, onSelect}: {
  architectures: Architecture[];
  selected: string;
  onSelect: (id: string) => void;
}) {
  const activeCard = useRef<HTMLButtonElement>(null);
  const drag = useRef<{pointer: number; x: number; left: number} | null>(null);

  useEffect(() => {
    activeCard.current?.scrollIntoView({block: 'nearest', inline: 'nearest'});
  }, [selected]);

  return (
    <section className="workspace-versions workspace-glass" aria-label="Architecture versions">
      <div className="version-picker-track"
        onPointerDown={event => {
          const track = event.currentTarget;
          if (event.pointerType !== 'mouse' || event.button !== 0 || track.scrollWidth <= track.clientWidth) return;
          drag.current = {pointer: event.pointerId, x: event.clientX, left: track.scrollLeft};
        }}
        onPointerMove={event => {
          const track = event.currentTarget;
          const start = drag.current;
          if (!start || start.pointer !== event.pointerId) return;
          const distance = event.clientX - start.x;
          if (!track.hasPointerCapture(event.pointerId)) {
            if (Math.abs(distance) < 5) return;
            track.setPointerCapture(event.pointerId);
          }
          track.scrollLeft = start.left - distance;
        }}
        onPointerUp={() => { drag.current = null; }}
        onPointerCancel={() => { drag.current = null; }}
        onPointerLeave={event => {
          if (!event.currentTarget.hasPointerCapture(event.pointerId)) drag.current = null;
        }}>
        {architectures.map(architecture => (
          <button type="button" className="version-picker-card" key={architecture.id}
            ref={architecture.id === selected ? activeCard : undefined}
            aria-pressed={architecture.id === selected} title={`${architecture.name} · ${architecture.id}`}
            onClick={() => onSelect(architecture.id)}>
            <ArchitectureThumbnail architecture={architecture} />
            <span>{cardTitle(architecture)}</span>
          </button>
        ))}
      </div>
    </section>
  );
}
