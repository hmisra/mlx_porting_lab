'use client';

import { useEffect, useRef, useState } from 'react';
import { getHealth } from '@/lib/api';

export interface BackendHealth {
  online: boolean;
  lastChecked: Date | null;
}

/**
 * Single source of truth for backend reachability.
 * Polls /api/health every 10s with an AbortController; cleans up on unmount.
 */
export function useBackendHealth(intervalMs = 10000): BackendHealth {
  const [online, setOnline] = useState(false);
  const [lastChecked, setLastChecked] = useState<Date | null>(null);
  const controllerRef = useRef<AbortController | null>(null);

  useEffect(() => {
    let cancelled = false;

    const check = async () => {
      controllerRef.current?.abort();
      const controller = new AbortController();
      controllerRef.current = controller;
      try {
        const res = await getHealth(controller.signal);
        if (!cancelled) {
          setOnline(res.status === 'ok');
          setLastChecked(new Date());
        }
      } catch {
        if (!cancelled && !controller.signal.aborted) {
          setOnline(false);
          setLastChecked(new Date());
        }
      }
    };

    check();
    const id = setInterval(check, intervalMs);

    return () => {
      cancelled = true;
      clearInterval(id);
      controllerRef.current?.abort();
    };
  }, [intervalMs]);

  return { online, lastChecked };
}
