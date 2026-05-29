'use client';

import { ArrowRight, Lock, RefreshCw } from 'lucide-react';
import type { AdapterInfo } from '@/lib/api';
import { StatusBadge } from '@/components/ui/StatusBadge';
import { Skeleton } from '@/components/ui/Skeleton';

interface AdapterGalleryProps {
  adapters: AdapterInfo[];
  loading: boolean;
  error: string | null;
  online: boolean;
  onRetry: () => void;
  onStart: (adapter: string) => void;
}

export function AdapterGallery({
  adapters,
  loading,
  error,
  online,
  onRetry,
  onStart,
}: AdapterGalleryProps) {
  if (loading) {
    return (
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-3">
        {Array.from({ length: 4 }).map((_, i) => (
          <div key={i} className="card space-y-4 p-5">
            <div className="flex items-center justify-between">
              <Skeleton className="h-5 w-40" />
              <Skeleton className="h-5 w-24" />
            </div>
            <Skeleton className="h-4 w-full" />
            <Skeleton className="h-4 w-2/3" />
            <Skeleton className="h-9 w-36" />
          </div>
        ))}
      </div>
    );
  }

  if (error) {
    return (
      <div className="card flex flex-col items-center gap-4 p-10 text-center">
        <p className="text-sm text-danger">Failed to load adapters.</p>
        <p className="max-w-md font-mono text-xs text-faint">{error}</p>
        <button className="btn-ghost" onClick={onRetry}>
          <RefreshCw className="h-4 w-4" /> Retry
        </button>
      </div>
    );
  }

  return (
    <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-3">
      {adapters.map((a, i) => {
        const disabled = a.effort === 'not_implemented';
        return (
          <div
            key={a.name}
            className={`card card-hover flex animate-fadeUp flex-col p-5 ${
              disabled ? 'opacity-55' : ''
            }`}
            style={{ animationDelay: `${i * 60}ms` }}
          >
            <div className="flex items-start justify-between gap-3">
              <div className="flex items-center gap-2">
                {disabled && <Lock className="h-4 w-4 text-faint" />}
                <h3 className="font-display text-lg font-semibold leading-tight text-ink">
                  {a.display_name}
                </h3>
              </div>
              <StatusBadge kind="effort" effort={a.effort} />
            </div>

            <p className="mt-3 flex-1 text-sm text-muted">{a.description}</p>

            <div className="mt-4 border-t border-hairline pt-3">
              <p className="font-mono text-[11px] text-faint">
                <span className="text-muted">recommended_for:</span>{' '}
                {a.recommended_for}
              </p>
            </div>

            <div className="mt-4">
              {disabled ? (
                <button className="btn-ghost" disabled>
                  <Lock className="h-4 w-4" /> Not available
                </button>
              ) : (
                <button
                  className="btn-primary"
                  disabled={!online}
                  onClick={() => onStart(a.name)}
                  title={!online ? 'Backend offline' : undefined}
                >
                  Start conversion <ArrowRight className="h-4 w-4" />
                </button>
              )}
            </div>
          </div>
        );
      })}
    </div>
  );
}
