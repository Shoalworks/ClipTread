"use client";

import { useEffect, useRef } from "react";
import type { PlayerHandle } from "./player";
import styles from "./tagger.module.css";

interface FilePlayerProps {
  url: string;
  onReady: (player: PlayerHandle | null) => void;
  onTime: (seconds: number) => void;
  /** Playback problems (e.g. play() refused). The player stays on screen. */
  onError: (message: string) => void;
  /** The <video> element couldn't load or decode the file. Defaults to onError. */
  onLoadError?: (message: string) => void;
  /** Shown when the browser can't load or decode the video. */
  loadErrorMessage?: string;
}

/** A video from a URL (a local file's object URL, or a stream link) in a plain <video> element. */
export function FilePlayer({
  url,
  onReady,
  onTime,
  onError,
  onLoadError,
  loadErrorMessage,
}: FilePlayerProps) {
  const ref = useRef<HTMLVideoElement>(null);

  useEffect(() => {
    const video = ref.current;
    if (!video) return;
    onReady({
      currentTime: () => video.currentTime,
      duration: () => video.duration,
      paused: () => video.paused,
      seek: (s) => {
        video.currentTime = s;
      },
      play: () => {
        video.play().catch((err: unknown) => {
          // A pause() before play() resolves (e.g. Space pressed twice while loading) rejects
          // with AbortError. That's not a problem with the video, so ignore it.
          if (err instanceof DOMException && err.name === "AbortError") return;
          onError("Could not play the video.");
        });
      },
      pause: () => video.pause(),
    });
    return () => onReady(null);
  }, [url, onReady, onError]);

  return (
    <video
      ref={ref}
      className={styles.video}
      src={url}
      controls
      onTimeUpdate={(e) => onTime(e.currentTarget.currentTime)}
      onSeeked={(e) => onTime(e.currentTarget.currentTime)}
      onError={() =>
        (onLoadError ?? onError)(
          loadErrorMessage ?? "Could not load this video. The browser may not support its format.",
        )
      }
    />
  );
}
