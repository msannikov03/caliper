"""The first picture of a video, as a JPEG on stdout.

    python -E first_picture.py VIDEO

A LeRobot dataset's videos are AV1, which not every computer can show. A Python that has LeRobot can
read them, with one of these three: which one it has depends on how it was installed.
"""

import io
import sys


def with_av(path):
    import av

    with av.open(path) as video:
        return next(video.decode(video=0)).to_ndarray(format="rgb24")


def with_torchcodec(path):
    from torchcodec.decoders import VideoDecoder

    return VideoDecoder(path)[0].permute(1, 2, 0).numpy()


def with_cv2(path):
    import cv2

    good, picture = cv2.VideoCapture(path).read()
    if not good:
        raise ValueError("it cannot read this one")
    return cv2.cvtColor(picture, cv2.COLOR_BGR2RGB)


def main():
    why = []
    for read in (with_av, with_torchcodec, with_cv2):
        try:
            picture = read(sys.argv[1])
            break
        except Exception as e:
            why.append(f"{read.__name__[5:]}: {type(e).__name__}: {e}".splitlines()[0])
    else:
        sys.exit("this Python cannot read the video (" + "; ".join(why) + ")")
    from PIL import Image

    jpeg = io.BytesIO()
    Image.fromarray(picture).save(jpeg, "JPEG", quality=90)
    sys.stdout.buffer.write(jpeg.getvalue())


if __name__ == "__main__":
    main()
