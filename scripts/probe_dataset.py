"""Quick probe of public streaming video+audio datasets on Hugging Face."""

from datasets import load_dataset
import io
import av

def probe_finevideo(n=3):
    print("Probing HuggingFaceFV/finevideo (streaming)...")
    ds = load_dataset("HuggingFaceFV/finevideo", split="train", streaming=True)
    for i, sample in enumerate(ds):
        keys = list(sample.keys())
        mp4_bytes = sample.get("mp4")
        meta = sample.get("json")
        dur = None
        has_audio = False
        has_video = False
        w = h = 0
        if mp4_bytes is not None:
            size_mb = len(mp4_bytes) / (1024 * 1024)
            try:
                container = av.open(io.BytesIO(mp4_bytes))
                has_video = len(container.streams.video) > 0
                has_audio = len(container.streams.audio) > 0
                if container.duration:
                    dur = container.duration / av.time_base
                if has_video:
                    vs = container.streams.video[0]
                    w, h = vs.width, vs.height
                container.close()
            except Exception as e:
                print(f"  [{i}] decode error: {e}")
        else:
            size_mb = 0
        title = ""
        if isinstance(meta, dict):
            title = str(meta.get("video_title", meta.get("title", "")))[:60]
        print(
            f"  [{i}] keys={keys} size={size_mb:.2f}MB dur={dur}s "
            f"video={has_video}({w}x{h}) audio={has_audio} title={title!r}"
        )
        if i + 1 >= n:
            break

if __name__ == "__main__":
    probe_finevideo(5)
