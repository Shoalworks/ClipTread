"use client";

import { useEffect, useRef } from "react";
import type { PlayerHandle } from "./player";
import styles from "./tagger.module.css";

interface FilePlayerProps {
  url: string;
  onReady: (player: PlayerHandle | null) => void;
  onTime: (seconds: number) => void;
  onError: (message: string) => void;
}

/** A local video file in a plain <video> element. */
export function FilePlayer({ url, onReady, onTime, onError }: FilePlayerProps) {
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
        video.play().catch(() => onError("Could not play the video."));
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
    />
  );
}
