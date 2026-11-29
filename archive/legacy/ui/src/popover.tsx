import { useEffect, useRef, type ReactNode } from 'react';

/** Native disclosure + native form controls, with shared non-modal dismissal. */
export function Popover({ className, label, children }: { className: string; label: ReactNode; children: ReactNode }) {
  const ref = useRef<HTMLDetailsElement>(null);
  const focusFirst = () => ref.current?.querySelector<HTMLElement>('.popover-content input, .popover-content select, .popover-content button')?.focus();
  useEffect(() => {
    const root = ref.current!;
    let pointerSwitch = false;
    const closeOutside = (event: Event) => {
      // Let the next disclosure open before collapsing an inline mobile filter;
      // otherwise pointerdown moves its summary away from the pending click.
      if (event.type === 'pointerdown') {
        pointerSwitch = event.target instanceof Element && !!event.target.closest('[data-popover]');
        if (pointerSwitch) return;
      }
      if (event.type === 'focusin' && pointerSwitch) {
        pointerSwitch = false;
        if (event.target instanceof Element && event.target.matches('[data-popover]>summary')) return;
      }
      if (root.open && event.target instanceof Node && !root.contains(event.target)) root.open = false;
    };
    const escape = (event: KeyboardEvent) => {
      if (event.key === 'Escape' && root.open) {
        // Close the inner filter before Radix closes its containing mobile drawer.
        event.preventDefault(); event.stopImmediatePropagation();
        root.open = false; root.querySelector('summary')?.focus();
      }
    };
    const pointerEnd = () => { pointerSwitch = false; };
    const position = () => {
      if (!root.open) return;
      const rect = root.getBoundingClientRect();
      const width = Math.min(className === 'run-picker' ? 420 : 320, window.innerWidth - 24);
      const top = Math.min(rect.bottom + 6, window.innerHeight - 100);
      root.style.setProperty('--popover-left', `${Math.max(12, Math.min(rect.left, window.innerWidth - width - 12))}px`);
      root.style.setProperty('--popover-top', `${top}px`);
      root.style.setProperty('--popover-width', `${width}px`);
      root.style.setProperty('--popover-height', `${Math.max(80, window.innerHeight - top - 12)}px`);
    };
    const toggle = () => {
      if (!root.open) return;
      document.querySelectorAll<HTMLDetailsElement>('details[data-popover][open]').forEach(other => { if (other !== root) other.open = false; });
      position(); focusFirst();
    };
    document.addEventListener('pointerdown', closeOutside, true);
    document.addEventListener('pointerup', pointerEnd, true);
    document.addEventListener('focusin', closeOutside);
    document.addEventListener('keydown', escape, true);
    window.addEventListener('resize', position);
    window.addEventListener('scroll', position, true);
    root.addEventListener('toggle', toggle);
    return () => {
      document.removeEventListener('pointerdown', closeOutside, true);
      document.removeEventListener('pointerup', pointerEnd, true);
      document.removeEventListener('focusin', closeOutside);
      document.removeEventListener('keydown', escape, true);
      window.removeEventListener('resize', position);
      window.removeEventListener('scroll', position, true);
      root.removeEventListener('toggle', toggle);
    };
  }, [className]);
  return <details ref={ref} className={className} data-popover onKeyDown={event => {
    if (event.key === 'ArrowDown' && event.target === ref.current?.querySelector('summary')) {
      event.preventDefault(); ref.current.open = true; focusFirst();
    }
  }}><summary>{label}</summary><div className="popover-content">{children}</div></details>;
}
