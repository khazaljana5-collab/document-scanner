"""Interactive Document Scanner and Perspective Corrector.

COSC4373 Computer Vision project - Jana Khazal & Ghade Almutairi.

This program started from the open-source scanner by jo-he-cityzen
(https://github.com/jo-he-cityzen/document-scanner, main.py). We kept its
main idea (blur -> Canny -> biggest 4-corner contour -> perspective warp) and
added the parts our project needs:
  * open any image (file dialog or command line) or capture from the webcam
  * dilation + erosion so small gaps in the page border are closed
  * checks on the contour (4 corners, convex, at least 5 % of the image)
    and a clear "no page found" message instead of returning the photo
  * manual corners: the user clicks the 4 corners when detection fails
  * output size from the real side lengths (not a fixed 480 x 640)
  * the scan is turned to portrait, and a Rotate button turns it by 90 degrees
  * black-and-white scan with adaptive thresholding
  * an app with buttons that shows the photo and the flat scan side by side,
    and downloads the scan as PNG, JPG or PDF

References (where the code comes from):
  [R1] jo-he-cityzen, "document-scanner", GitHub, main.py
       https://github.com/jo-he-cityzen/document-scanner
       -> our starting point: blur, Canny, biggest 4-point contour,
          corner ordering with sum/diff, getPerspectiveTransform + warpPerspective
  [R2] OpenCV documentation, "Canny Edge Detection" tutorial
       https://docs.opencv.org/4.x/da/d22/tutorial_py_canny.html
  [R3] OpenCV documentation, "Morphological Transformations" tutorial
       https://docs.opencv.org/4.x/d9/d61/tutorial_py_morphological_ops.html
  [R4] OpenCV documentation, "Contours" tutorials (findContours, approxPolyDP,
       isContourConvex)  https://docs.opencv.org/4.x/d3/d05/tutorial_py_table_of_contents_contours.html
  [R5] OpenCV documentation, "Geometric Transformations of Images"
       (getPerspectiveTransform, warpPerspective)
       https://docs.opencv.org/4.x/da/d6e/tutorial_py_geometric_transformations.html
  [R6] OpenCV documentation, "Image Thresholding" (adaptiveThreshold)
       https://docs.opencv.org/4.x/d7/d4d/tutorial_py_thresholding.html
  [R7] Python documentation, "tkinter" and "tkinter.filedialog"
       https://docs.python.org/3/library/tkinter.html
  [R8] Pillow documentation, "ImageTk" and saving PDF files
       https://pillow.readthedocs.io/
  Parts of this code were written with help from Claude (Anthropic AI assistant).

Usage:
    python main.py                      # open the app
    python main.py input_images/real_photo1.jpg   # open the app with this photo
    python main.py input_images/real_photo1.jpg --steps   # show every step
"""
import sys
from pathlib import Path

import cv2
import numpy as np

# ---------------------------------------------------------------- settings
CANNY_LOW, CANNY_HIGH = 50, 150   # original repo used (190, 190)
MIN_AREA_RATIO = 0.05             # the page must cover at least 5 % of the image
BW_BLOCK, BW_C = 31, 10           # adaptive threshold window and constant
TRIM = 0.015                      # part of the page cut from each side after the warp
WORK_HEIGHT = 1000                # photos are made smaller before finding the page
VIEW_HEIGHT = 800                 # height of the window on screen


# ------------------------------------------------------------- processing
def preprocess(img):
    # Reference: [R1] (gray + GaussianBlur + Canny), [R2] Canny, [R3] dilate/erode.
    # Our change: lower Canny thresholds and the dilate + erode step.
    """Grayscale, blur, Canny edges, then close gaps with dilation + erosion."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 1)
    canny = cv2.Canny(blurred, CANNY_LOW, CANNY_HIGH)
    kernel = np.ones((5, 5), np.uint8)
    closed = cv2.erode(cv2.dilate(canny, kernel, iterations=2), kernel, iterations=1)
    return gray, blurred, canny, closed


def order_corners(points):
    # Reference: [R1] - same sum / diff idea as biggestNew in the original main.py.
    """Same idea as the original repo: top-left has the smallest x+y,
    bottom-right the largest x+y, top-right the smallest y-x and
    bottom-left the largest y-x. Order: TL, TR, BL, BR."""
    pts = np.float32(points).reshape(4, 2)
    add = pts.sum(axis=1)
    dif = np.diff(pts, axis=1).ravel()
    return np.float32([pts[np.argmin(add)], pts[np.argmin(dif)],
                       pts[np.argmax(dif)], pts[np.argmax(add)]])


def find_document(edges):
    # Reference: [R1] contour loop, [R4] findContours / approxPolyDP / isContourConvex.
    # Our change: sort by area and the checks (convex, at least 5 % of the image).
    """Return the 4 page corners (TL, TR, BL, BR) or None if no page is found.
    We check the contours from biggest to smallest and take the first one that
    has 4 corners, is convex and is big enough."""
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = MIN_AREA_RATIO * edges.shape[0] * edges.shape[1]
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(contour) < min_area:
            break                               # the rest are even smaller
        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return order_corners(approx)
    return None


def detect(img):
    # Written by us: work on a smaller copy and try two edge maps.
    """Find the page on a smaller copy of the photo (WORK_HEIGHT pixels high),
    then scale the corners back. Big phone photos (4032 x 3024) have so much
    detail, like wood grain, that the page border gets lost in the edges.
    We try two edge maps: the plain Canny edges first (best when the desk is
    busy, because dilation would join the page with things around it), then
    the dilated + eroded edges (best when the page border has small gaps)."""
    scale = min(1.0, WORK_HEIGHT / img.shape[0])
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    _, _, canny, closed = preprocess(small)
    for edges in (canny, closed):
        corners = find_document(edges)
        if corners is not None:
            return corners / scale
    return None


def warp(img, corners):
    # Reference: [R1] and [R5] getPerspectiveTransform / warpPerspective.
    # Our change: real page size from the side lengths and the border trim.
    """Perspective transform. The output width/height are the longer of the
    two opposite sides, so the page keeps its real shape."""
    tl, tr, bl, br = corners
    w = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
    h = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))
    dst = np.float32([[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]])
    matrix = cv2.getPerspectiveTransform(np.float32(corners), dst)
    page = cv2.warpPerspective(img, matrix, (w, h))
    # cut a thin strip (1.5 %) from every side so no desk is left at the edges
    t = int(TRIM * min(w, h))
    return page[t:h - t, t:w - t] if t > 0 else page


def black_white(page):
    # Reference: [R6] adaptiveThreshold (Gaussian).
    """Adaptive threshold: each pixel is compared with its neighbours,
    so shadows on the page do not turn whole areas black."""
    gray = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, BW_BLOCK, BW_C)


def make_portrait(page):
    # Written by us. cv2.rotate is from the OpenCV documentation.
    """Most documents are portrait. If the flat page came out wider than it is
    tall (for example the photo was taken sideways), turn it 90 degrees.
    If it ends up upside down, the user can press Rotate in the app."""
    h, w = page.shape[:2]
    return cv2.rotate(page, cv2.ROTATE_90_CLOCKWISE) if w > h else page


def scan(img, corners=None):
    # Written by us: joins all the steps.
    """Full pipeline. Returns (corners, colour scan, b&w scan); the scans are
    None when no page is found and no corners were given."""
    if corners is None:
        corners = detect(img)
    if corners is None:
        return None, None, None
    page = make_portrait(warp(img, corners))
    return corners, page, black_white(page)


# ------------------------------------------------------------- drawing
def draw_corners(img, corners):
    # Reference: [R1] draws the outline with cv2.line; we use cv2.polylines.
    view = img.copy()
    if corners is not None:
        pts = corners[[0, 1, 3, 2]].astype(int).reshape(-1, 1, 2)   # around the outline
        thick = max(2, img.shape[0] // 250)
        cv2.polylines(view, [pts], True, (0, 255, 0), thick)
        for p in corners.astype(int):
            cv2.circle(view, tuple(p), thick * 3, (0, 0, 255), -1)
    return view


def fit(img, height=VIEW_HEIGHT):
    """Resize for the screen and return the scale we used."""
    scale = height / img.shape[0]
    return cv2.resize(img, (int(img.shape[1] * scale), height)), scale


def show_steps(img, corners):
    # Reference: [R1] shows each step with cv2.imshow.
    """Show every step in its own window, like the original repo."""
    gray, blurred, canny, closed = preprocess(cv2.resize(img, None, fx=WORK_HEIGHT / img.shape[0],
                                                         fy=WORK_HEIGHT / img.shape[0]))
    steps = [("1 Input", img), ("2 Gray", gray), ("3 Blurred", blurred), ("4 Canny", canny),
             ("5 Dilate+Erode", closed), ("6 Corners", draw_corners(img, corners))]
    for name, im in steps:
        cv2.imshow(name, fit(im, 480)[0])


# ------------------------------------------------------------- the app
def capture_camera():
    # Reference: OpenCV documentation, "Getting Started with Videos" (VideoCapture)
    # https://docs.opencv.org/4.x/dd/d43/tutorial_py_video_display.html
    """Live webcam preview with the detected outline; Space takes the photo."""
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        return None
    frame = None
    while True:
        ok, frame = cap.read()
        if not ok:
            frame = None
            break
        cv2.imshow("Camera - Space: take photo, Esc: cancel", draw_corners(frame, detect(frame)))
        key = cv2.waitKey(1) & 0xFF
        if key == 32:
            break
        if key == 27:
            frame = None
            break
    cap.release()
    cv2.destroyAllWindows()
    return frame


class ScannerApp:
    # Reference: [R7] tkinter buttons, labels and file dialogs, [R8] ImageTk and PDF saving.
    """Window with the photo on the left and the flat scan on the right.
    Buttons: Open Image, Camera, Manual Corners, Rotate, Colour / B&W, Download Scan."""

    BOX = 520   # size of each picture area on screen

    def __init__(self, root):
        import tkinter as tk
        self.tk = tk
        self.root = root
        root.title("Interactive Document Scanner")
        self.img = self.corners = self.page = self.bw = None
        self.use_bw = False
        self.clicks = []

        bar = tk.Frame(root, padx=8, pady=8)
        bar.pack(fill="x")
        for text, cmd in [("Open Image", self.open_image), ("Camera", self.camera),
                          ("Manual Corners", self.manual), ("Rotate", self.rotate),
                          ("Colour / B&W", self.toggle_bw),
                          ("Download Scan", self.download)]:
            tk.Button(bar, text=text, command=cmd, padx=10, pady=4).pack(side="left", padx=4)

        area = tk.Frame(root, padx=8)
        area.pack()
        self.blank = tk.PhotoImage(width=self.BOX, height=self.BOX)   # keeps the areas BOX x BOX pixels
        self.left = tk.Label(area, image=self.blank, text="Photo", compound="center", bg="#222", fg="white")
        self.right = tk.Label(area, image=self.blank, text="Scan", compound="center", bg="#222", fg="white")
        self.left.pack(side="left", padx=4, pady=4)
        self.right.pack(side="left", padx=4, pady=4)
        self.left.bind("<Button-1>", self.on_click)
        self.status = tk.StringVar(value="Open an image to start.")
        tk.Label(root, textvariable=self.status, anchor="w", padx=10, pady=6).pack(fill="x")

    # ---- showing pictures
    def picture(self, im):
        from PIL import Image, ImageTk
        rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB) if im.ndim == 3 else im
        pil = Image.fromarray(rgb)
        pil.thumbnail((self.BOX, self.BOX))
        return ImageTk.PhotoImage(pil)

    def refresh(self):
        if self.img is None:
            return
        shown = draw_corners(self.img, self.corners)
        for x, y in self.clicks:
            cv2.circle(shown, (int(x), int(y)), max(6, self.img.shape[0] // 120), (0, 0, 255), -1)
        self.left_pic = self.picture(shown)
        self.left.configure(image=self.left_pic, text="", width=self.BOX, height=self.BOX)
        if self.page is not None:
            self.right_pic = self.picture(self.bw if self.use_bw else self.page)
            self.right.configure(image=self.right_pic, text="", width=self.BOX, height=self.BOX)
        else:
            self.right.configure(image=self.blank, text="No page found.\nClick Manual Corners.")

    def set_image(self, img):
        self.img, self.clicks = img, []
        self.corners, self.page, self.bw = scan(img)
        self.status.set("Page found. Click Download Scan to save it." if self.page is not None
                        else "No page found. Click Manual Corners and click the 4 corners of the page.")
        self.refresh()

    # ---- buttons
    def open_image(self, path=None):
        from tkinter import filedialog
        path = path or filedialog.askopenfilename(title="Choose a document photo",
                                                  filetypes=[("Images", "*.jpg *.jpeg *.png")])
        if path:
            img = cv2.imread(path)
            if img is None:
                self.status.set("Could not open this file.")
            else:
                self.set_image(img)

    def camera(self):
        frame = capture_camera()
        if frame is None:
            self.status.set("No camera found, or cancelled.")
        else:
            self.set_image(frame)

    def manual(self):
        if self.img is not None:
            self.clicks = []
            self.status.set("Click the 4 corners of the page on the left picture.")
            self.refresh()

    def on_click(self, event):
        if self.img is None or not self.status.get().startswith("Click the 4"):
            return
        # map the click from the shown picture back to the full photo
        h, w = self.img.shape[:2]
        scale = min(self.BOX / w, self.BOX / h)
        x0 = (self.left.winfo_width() - w * scale) / 2
        y0 = (self.left.winfo_height() - h * scale) / 2
        x, y = (event.x - x0) / scale, (event.y - y0) / scale
        if 0 <= x < w and 0 <= y < h:
            self.clicks.append((x, y))
        if len(self.clicks) == 4:
            self.corners, self.page, self.bw = scan(self.img, order_corners(self.clicks))
            self.clicks = []
            self.status.set("Page corrected. Click Download Scan to save it.")
        self.refresh()

    def rotate(self):
        """Turn the scan 90 degrees clockwise (both colour and B&W)."""
        if self.page is not None:
            self.page = cv2.rotate(self.page, cv2.ROTATE_90_CLOCKWISE)
            self.bw = cv2.rotate(self.bw, cv2.ROTATE_90_CLOCKWISE)
            self.refresh()

    def toggle_bw(self):
        self.use_bw = not self.use_bw
        self.refresh()

    def download(self):
        from tkinter import filedialog
        if self.page is None:
            self.status.set("There is no scan yet.")
            return
        path = filedialog.asksaveasfilename(title="Save the scan", initialfile="scan.png",
                                            defaultextension=".png",
                                            filetypes=[("PNG image", "*.png"), ("JPEG image", "*.jpg"),
                                                       ("PDF file", "*.pdf")])
        if not path:
            return
        out = self.bw if self.use_bw else self.page
        if path.lower().endswith(".pdf"):
            from PIL import Image
            rgb = cv2.cvtColor(out, cv2.COLOR_BGR2RGB) if out.ndim == 3 else out
            Image.fromarray(rgb).convert("RGB").save(path, "PDF", resolution=150)
        else:
            cv2.imwrite(path, out)
        self.status.set("Saved: " + path)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--steps" in sys.argv and args:                 # show every step, like the original repo
        img = cv2.imread(args[0])
        show_steps(img, detect(img))
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return
    import tkinter as tk
    root = tk.Tk()
    app = ScannerApp(root)
    if args:
        root.after(100, lambda: app.open_image(args[0]))
    root.mainloop()


if __name__ == "__main__":
    main()
