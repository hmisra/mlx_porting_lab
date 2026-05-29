'use client';

import { useEffect, useRef } from 'react';
import { WifiOff } from 'lucide-react';
import { toast } from 'sonner';
import { useBackendHealth } from '@/hooks/useBackendHealth';

/**
 * Sticky top banner shown ONLY when the backend is offline.
 * Fires a success toast on the offline -> online transition.
 */
export function BackendStatusBanner() {
  const { online } = useBackendHealth();
  const prevOnline = useRef<boolean | null>(null);

  useEffect(() => {
    if (prevOnline.current === false && online === true) {
      toast.success('Backend connected');
    }
    prevOnline.current = online;
  }, [online]);

  if (online) return null;

  return (
    <div className="sticky top-0 z-50 flex items-center gap-3 border-b border-danger/30 bg-danger/10 px-5 py-2.5 text-sm text-danger">
      <WifiOff className="h-4 w-4 shrink-0" />
      <span className="font-body">
        Backend offline — start it:{' '}
        <code className="font-mono text-[12.5px]">
          cd api &amp;&amp; uvicorn app.main:app --port 8000
        </code>{' '}
        (or{' '}
        <code className="font-mono text-[12.5px]">./run-dev.sh</code>)
      </span>
    </div>
  );
}

/**
 * Compact live status pill for the top bar.
 */
export function BackendStatusPill() {
  const { online } = useBackendHealth();

  return (
    <span
      className={`inline-flex items-center gap-2 rounded-full border px-3 py-1 text-xs font-mono ${
        online
          ? 'border-success/30 bg-success/10 text-success'
          : 'border-danger/30 bg-danger/10 text-danger'
      }`}
    >
      <span
        className={`h-1.5 w-1.5 rounded-full ${
          online ? 'animate-pulseDot bg-success' : 'bg-danger'
        }`}
      />
      {online ? 'API online' : 'API offline'}
    </span>
  );
}
