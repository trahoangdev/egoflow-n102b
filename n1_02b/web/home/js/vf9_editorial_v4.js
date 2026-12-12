/**
 * N1-02B VF 9 Urban Story V4 — Progressive Single-Fire Chapter Reveal
 *
 * Accessibility contract (Modern Web Guidance + UI/UX Pro Max):
 * - Static HTML starts 100% visible (no opacity-0 trap if JS fails or blocks).
 * - Under prefers-reduced-motion: reduce, chapters stay permanently static & visible.
 * - Direct anchor links (#chapter-*), keyboard focus inside a chapter, or chapters
 *   already above/in viewport stay visible immediately without transition traps.
 * - Offscreen chapters below the fold receive a single-fire 220 ms reveal
 *   (opacity 0->1, translateY 12px->0) via IntersectionObserver and stay visible.
 */

function isReducedMotion() {
  return (
    typeof window !== 'undefined' &&
    typeof window.matchMedia === 'function' &&
    window.matchMedia('(prefers-reduced-motion: reduce)').matches
  );
}

function getHashTargetChapter(chapters) {
  const rawHash = typeof window !== 'undefined' ? window.location.hash : '';
  if (!rawHash || rawHash.length < 2) return null;
  const targetId = rawHash.slice(1);
  const targetEl = document.getElementById(targetId);
  if (!targetEl) return null;
  return chapters.find((ch) => ch === targetEl || ch.contains(targetEl)) || null;
}

export function initEditorialChapterReveal(options = {}) {
  if (typeof document === 'undefined') return null;
  const root = options.root || document.getElementById('vf9-story-release');
  if (!root) return null;

  const projectHome = document.getElementById('project-home');
  const chapters = Array.from(root.querySelectorAll('[data-editorial-chapter]'));
  if (chapters.length === 0) return null;

  let observer = null;
  let initialized = false;

  const revealChapter = (chapter, { immediate = false } = {}) => {
    if (!chapter) return;
    chapter.classList.remove('is-reveal-pending');
    if (immediate) {
      chapter.classList.remove('is-revealed');
      chapter.dataset.revealed = 'true';
    } else {
      chapter.classList.add('is-revealed');
      chapter.dataset.revealed = 'true';
    }
    if (observer) {
      observer.unobserve(chapter);
    }
  };

  const revealAllImmediate = () => {
    for (const ch of chapters) {
      revealChapter(ch, { immediate: true });
    }
    if (observer) {
      observer.disconnect();
      observer = null;
    }
  };

  const setupObserver = () => {
    if (initialized) return;
    if (projectHome && projectHome.hidden) return;
    initialized = true;

    if (
      isReducedMotion() ||
      typeof IntersectionObserver !== 'function'
    ) {
      revealAllImmediate();
      return;
    }

    const hashChapter = getHashTargetChapter(chapters);
    const vh = window.innerHeight || 900;

    observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (entry.isIntersecting || entry.boundingClientRect.top <= vh * 0.92) {
            revealChapter(entry.target);
          }
        }
      },
      {
        threshold: 0.06,
        rootMargin: '0px 0px -36px 0px',
      }
    );

    for (const ch of chapters) {
      const rect = ch.getBoundingClientRect();
      const hasFocusInside =
        document.activeElement && (ch === document.activeElement || ch.contains(document.activeElement));
      const alreadyAtOrAboveFold = rect.top <= vh * 0.92;
      if (ch === hashChapter || hasFocusInside || alreadyAtOrAboveFold) {
        revealChapter(ch, { immediate: true });
      } else {
        ch.classList.add('is-reveal-pending');
        ch.dataset.revealed = 'false';
        observer.observe(ch);
      }
    }
  };

  const onFocusIn = (event) => {
    const ch = chapters.find((c) => c === event.target || c.contains(event.target));
    if (ch && ch.classList.contains('is-reveal-pending')) {
      revealChapter(ch);
    }
  };

  const onHashChange = () => {
    const hashChapter = getHashTargetChapter(chapters);
    if (hashChapter) {
      revealChapter(hashChapter, { immediate: true });
    }
  };

  root.addEventListener('focusin', onFocusIn);
  window.addEventListener('hashchange', onHashChange);

  let motionMq = null;
  const onMotionChange = () => {
    if (isReducedMotion()) {
      revealAllImmediate();
    }
  };
  if (typeof window.matchMedia === 'function') {
    motionMq = window.matchMedia('(prefers-reduced-motion: reduce)');
    if (typeof motionMq.addEventListener === 'function') {
      motionMq.addEventListener('change', onMotionChange);
    }
  }

  let visibilityObserver = null;
  if (projectHome && projectHome.hidden && typeof MutationObserver === 'function') {
    visibilityObserver = new MutationObserver(() => {
      if (!projectHome.hidden) {
        setupObserver();
        if (initialized && visibilityObserver) {
          visibilityObserver.disconnect();
          visibilityObserver = null;
        }
      }
    });
    visibilityObserver.observe(projectHome, { attributes: true, attributeFilter: ['hidden'] });
  } else {
    setupObserver();
  }

  return {
    revealAllImmediate,
    refresh() {
      if (!initialized) {
        setupObserver();
        return;
      }
      const vh = window.innerHeight || 900;
      for (const ch of chapters) {
        if (ch.classList.contains('is-reveal-pending')) {
          const rect = ch.getBoundingClientRect();
          if (rect.top <= vh * 0.92) {
            revealChapter(ch);
          }
        }
      }
    },
    destroy() {
      root.removeEventListener('focusin', onFocusIn);
      window.removeEventListener('hashchange', onHashChange);
      if (motionMq && typeof motionMq.removeEventListener === 'function') {
        motionMq.removeEventListener('change', onMotionChange);
      }
      if (observer) {
        observer.disconnect();
        observer = null;
      }
      if (visibilityObserver) {
        visibilityObserver.disconnect();
        visibilityObserver = null;
      }
    },
  };
}

if (typeof document !== 'undefined') {
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', () => initEditorialChapterReveal(), { once: true });
  } else {
    initEditorialChapterReveal();
  }
}
