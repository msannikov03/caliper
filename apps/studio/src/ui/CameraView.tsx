import { invoke } from "@tauri-apps/api/core";
import { useEffect, useRef, type ReactNode } from "react";
import "./rec.css";

/** Between two pictures of the preview. */
const LOOK_MS = 80;

/** What a camera sees now, and what is laid over it. */
export function CameraView({ id, name, error, children }: { id: string; name: string; error: string | null; children?: ReactNode }) {
  const img = useRef<HTMLImageElement>(null);
  useEffect(() => {
    let on = true;
    const urls: string[] = [];
    let timer: ReturnType<typeof setTimeout> | undefined;
    const look = async () => {
      try {
        const jpeg = await invoke<ArrayBuffer>("rec_picture", { id });
        if (on && img.current && jpeg.byteLength > 0) {
          const next = URL.createObjectURL(new Blob([jpeg], { type: "image/jpeg" }));
          urls.push(next);
          // those before it go once it is there (or cannot be shown)
          img.current.onload = img.current.onerror = () => {
            while (urls[0] !== next) URL.revokeObjectURL(urls.shift()!);
          };
          img.current.src = next;
        }
      } catch {
        // the feed has just ended: its error comes with the status
      }
      if (on) timer = setTimeout(() => void look(), LOOK_MS);
    };
    void look();
    return () => {
      on = false;
      clearTimeout(timer);
      urls.forEach((url) => URL.revokeObjectURL(url));
    };
  }, [id]);
  return (
    <div className={`rec-view${error ? " off" : ""}`} title={error ?? name}>
      <img ref={img} alt={`what ${name} sees`} />
      {children}
    </div>
  );
}
