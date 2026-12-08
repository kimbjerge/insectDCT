import queue
import threading

import cv2
import numpy as np


class FastMotionEnhancement:

    def __init__(self):
        self.imgPrevGray = None
        self.imgPrevDiff = None
        self.imgPrev = None

    def motion_image(self, im):
        img_gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        img_gray = cv2.GaussianBlur(img_gray, ksize=(5,5), sigmaX=0)
        if self.imgPrevGray is None:
            self.imgPrevGray = img_gray
        imgDiff = cv2.absdiff(self.imgPrevGray, img_gray)
        if self.imgPrevDiff is None:
            self.imgPrevDiff = imgDiff
        imgSumDiff = cv2.add(self.imgPrevDiff, imgDiff)
        if self.imgPrev is None:
            self.imgPrev = im.copy()

        imgPrev = self.imgPrev
        b, g, r = cv2.split(imgPrev)
        blue = ((b.astype(np.uint16) + r) >> 1).astype(np.uint8)
        imgMotion = cv2.merge([blue, g, imgSumDiff])

        self.imgPrevGray = img_gray
        self.imgPrevDiff = imgDiff
        self.imgPrev = im

        return imgMotion, imgPrev


class FrameReader:

    def __init__(self, cap, frame_stride=1, mie=None, queue_size=6):
        self.cap = cap
        self.frame_stride = frame_stride
        self.mie = mie
        self.error = None
        self.frames = queue.Queue(maxsize=queue_size)
        self.results = queue.Queue(maxsize=queue_size)
        threading.Thread(target=self.decode, daemon=True).start()
        threading.Thread(target=self.enhance, daemon=True).start()

    def decode(self):
        try:
            frame_count = 0
            while True:
                success, frame = self.cap.read()
                if not success:
                    break
                if frame_count % self.frame_stride == 0:
                    self.frames.put((frame_count, frame))
                frame_count += 1
        except Exception as e:
            self.error = e
        self.frames.put(None)

    def enhance(self):
        try:
            while True:
                item = self.frames.get()
                if item is None:
                    break
                frame_count, frame = item
                motion = None
                if self.mie is not None:
                    motion = self.mie.motion_image(frame)
                self.results.put((frame_count, frame, motion))
        except Exception as e:
            self.error = e
        self.results.put(None)

    def __iter__(self):
        while True:
            item = self.results.get()
            if item is None:
                if self.error is not None:
                    raise self.error
                return
            yield item


class AsyncMovieWriter:

    def __init__(self, writer, dim, queue_size=16):
        self.writer = writer
        self.dim = dim
        self.error = None
        self.frames = queue.Queue(maxsize=queue_size)
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def run(self):
        while True:
            frame = self.frames.get()
            if frame is None:
                return
            if self.error is None:
                try:
                    image = cv2.resize(frame, self.dim, interpolation=cv2.INTER_AREA)
                    self.writer.write(image)
                except Exception as e:
                    self.error = e

    def put(self, frame):
        if self.error is not None:
            raise self.error
        self.frames.put(frame)

    def close(self):
        self.frames.put(None)
        self.thread.join()
        if self.error is not None:
            raise self.error
