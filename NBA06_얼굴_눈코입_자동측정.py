# -*- coding: utf-8 -*-
"""
NBA Live 얼굴 텍스처 눈·코·입 자동 측정 도구
필요 패키지: pip install pillow opencv-python
"""
import os
import csv
import math
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk, ImageDraw
import cv2
import numpy as np

APP_TITLE = "NBA Live 얼굴 텍스처 자동측정 도구"
IMAGE_EXTS = (".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff")


def load_cascade(filename):
    path = os.path.join(cv2.data.haarcascades, filename)
    cascade = cv2.CascadeClassifier(path)
    if cascade.empty():
        raise RuntimeError("OpenCV 얼굴 인식 파일을 불러오지 못했습니다: " + filename)
    return cascade


def center(box):
    x, y, w, h = box
    return (x + w / 2.0, y + h / 2.0)


def detect_features(image_path, face_cascade, eye_cascade, nose_cascade, mouth_cascade):
    # OpenCV imread는 일부 BMP 인코딩/경로에서 빈 이미지를 반환할 수 있어
    # Pillow로 먼저 읽은 뒤 NumPy 배열을 OpenCV에 전달한다.
    pil = Image.open(image_path).convert("RGB")
    rgb = np.asarray(pil).copy()
    if rgb.size == 0:
        raise ValueError("이미지 데이터가 비어 있습니다.")
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape[:2]
    gray = cv2.equalizeHist(gray)
    faces = face_cascade.detectMultiScale(gray, 1.1, 4, minSize=(max(40, w // 10), max(40, h // 10)))
    if len(faces) == 0:
        return {"file": os.path.basename(image_path), "width": w, "height": h,
                "status": "얼굴 미검출", "face": None, "eyes": None, "nose": None, "mouth": None}
    # 화면 중앙에 가장 가깝고 면적이 큰 얼굴을 우선 선택
    fx, fy, fw, fh = max(faces, key=lambda b: (b[2] * b[3]) - 0.15 * ((b[0]+b[2]/2-w/2)**2 + (b[1]+b[3]/2-h/2)**2))
    roi = gray[fy:fy+fh, fx:fx+fw]
    # 눈은 얼굴 위쪽 절반에서 찾고, 좌우 한 쌍을 고른다.
    upper = roi[:int(fh * 0.62), :]
    eye_boxes = eye_cascade.detectMultiScale(upper, 1.08, 4, minSize=(max(8, fw//14), max(6, fh//22)))
    eye_boxes = sorted(eye_boxes, key=lambda b: b[2]*b[3], reverse=True)[:8]
    eye_pair = None
    pairs = []
    for i, a in enumerate(eye_boxes):
        for b in eye_boxes[i+1:]:
            ca, cb = center(a), center(b)
            if abs(ca[1]-cb[1]) < fh*0.18 and abs(ca[0]-cb[0]) > fw*0.12:
                left, right = sorted((ca, cb), key=lambda p:p[0])
                score = abs(left[1]-right[1]) + abs((left[1]+right[1])/2 - fh*0.30) * 0.25
                pairs.append((score, left, right))
    if pairs:
        _, le, re = min(pairs, key=lambda x:x[0])
        eyes = ((fx+le[0], fy+le[1]), (fx+re[0], fy+re[1]))
    else:
        eyes = None
    # 코와 입은 해당 세로 영역에서 별도로 탐색
    mid_y1, mid_y2 = int(fh*0.25), int(fh*0.78)
    nose_roi = roi[mid_y1:mid_y2, int(fw*0.18):int(fw*0.82)]
    noses = nose_cascade.detectMultiScale(nose_roi, 1.08, 5, minSize=(max(8,fw//16), max(8,fh//18)))
    nose = None
    if len(noses):
        nb = max(noses, key=lambda b:b[2]*b[3])
        nx = fx + int(fw*0.18) + nb[0] + nb[2]/2
        ny = fy + mid_y1 + nb[1] + nb[3]/2
        nose = (nx, ny)
    mouth_y1 = int(fh*0.48)
    mouth_roi = roi[mouth_y1:int(fh*0.95), int(fw*0.12):int(fw*0.88)]
    mouths = mouth_cascade.detectMultiScale(mouth_roi, 1.08, 5, minSize=(max(10,fw//12), max(5,fh//28)))
    mouth = None
    if len(mouths):
        mb = max(mouths, key=lambda b:b[2]*b[3])
        mx = fx + int(fw*0.12) + mb[0] + mb[2]/2
        my = fy + mouth_y1 + mb[1] + mb[3]/2
        mouth = (mx, my)
    return {"file": os.path.basename(image_path), "width": w, "height": h,
            "status": "측정 완료" if eyes and nose and mouth else "일부 특징 미검출",
            "face": (fx, fy, fw, fh), "eyes": eyes, "nose": nose, "mouth": mouth}


class FaceMeasureApp:
    def __init__(self, root):
        self.root = root
        self.root.title(APP_TITLE)
        self.root.geometry("980x700")
        self.results = []
        self.current_dir = ""
        self.preview_photo = None
        self.cascades = (
            load_cascade("haarcascade_frontalface_default.xml"),
            load_cascade("haarcascade_eye_tree_eyeglasses.xml"),
            load_cascade("haarcascade鼻.xml") if False else load_cascade("haarcascade_mcs_nose.xml")
                if os.path.exists(os.path.join(cv2.data.haarcascades, "haarcascade_mcs_nose.xml")) else None,
            load_cascade("haarcascade_smile.xml")
        )
        self.build_ui()

    def build_ui(self):
        top = ttk.Frame(self.root, padding=10)
        top.pack(fill="x")
        ttk.Button(top, text="얼굴 이미지 폴더 선택", command=self.choose_folder).pack(side="left")
        ttk.Button(top, text="측정 시작", command=self.run_measure).pack(side="left", padx=6)
        ttk.Button(top, text="CSV 저장", command=self.save_csv).pack(side="left")
        ttk.Button(top, text="평균 얼굴 이미지 저장", command=self.save_average).pack(side="left", padx=6)
        self.folder_label = ttk.Label(top, text="폴더를 선택해줘")
        self.folder_label.pack(side="left", padx=12)
        body = ttk.Panedwindow(self.root, orient="horizontal")
        body.pack(fill="both", expand=True, padx=10, pady=(0,10))
        left = ttk.Frame(body)
        right = ttk.Frame(body)
        body.add(left, weight=1)
        body.add(right, weight=2)
        ttk.Label(left, text="측정 파일 목록").pack(anchor="w")
        self.tree = ttk.Treeview(left, columns=("status",), show="tree headings", height=25)
        self.tree.heading("#0", text="파일명")
        self.tree.heading("status", text="결과")
        self.tree.column("#0", width=210)
        self.tree.column("status", width=120)
        self.tree.pack(fill="both", expand=True)
        self.tree.bind("<<TreeviewSelect>>", self.show_selected)
        ttk.Label(right, text="선택 이미지 / 인식 위치").pack(anchor="w")
        self.preview = tk.Canvas(right, bg="#242424", highlightthickness=0)
        self.preview.pack(fill="both", expand=True)
        self.summary = tk.Text(right, height=9, wrap="word")
        self.summary.pack(fill="x", pady=(8,0))
        self.summary.insert("end", "측정 결과가 여기에 표시돼.\n※ Haar 인식은 사진형 얼굴에서 잘 작동하고, 게임용 UV 텍스처·그림 얼굴에서는 놓칠 수 있어.")
        self.summary.configure(state="disabled")

    def choose_folder(self):
        path = filedialog.askdirectory(title="얼굴 텍스처 폴더 선택")
        if path:
            self.current_dir = path
            self.folder_label.config(text=path)
            self.results.clear()
            for item in self.tree.get_children():
                self.tree.delete(item)
            self.preview.delete("all")

    def run_measure(self):
        if not self.current_dir:
            messagebox.showinfo(APP_TITLE, "먼저 얼굴 이미지 폴더를 선택해줘.")
            return
        files = [os.path.join(self.current_dir, f) for f in sorted(os.listdir(self.current_dir))
                 if f.lower().endswith(IMAGE_EXTS)]
        if not files:
            messagebox.showwarning(APP_TITLE, "선택한 폴더에 이미지가 없어.")
            return
        self.results = []
        for item in self.tree.get_children():
            self.tree.delete(item)
        face_cascade, eye_cascade, nose_cascade, mouth_cascade = self.cascades
        for path in files:
            try:
                # 코 cascade가 OpenCV 기본 배포본에 없는 경우 코 위치는 비율 기반 참고값으로 표시
                result = detect_features(path, face_cascade, eye_cascade,
                                          nose_cascade, mouth_cascade) if nose_cascade else None
                if result is None:
                    result = self.detect_without_nose(path, face_cascade, eye_cascade, mouth_cascade)
                self.results.append(result)
                self.tree.insert("", "end", iid=str(len(self.results)-1),
                                 text=result["file"], values=(result["status"],))
            except Exception as exc:
                result = {"file": os.path.basename(path), "width": 0, "height": 0,
                          "status": "오류: " + str(exc), "face": None, "eyes": None, "nose": None, "mouth": None}
                self.results.append(result)
                self.tree.insert("", "end", iid=str(len(self.results)-1), text=result["file"], values=(result["status"],))
        self.update_summary()
        if self.results:
            self.tree.selection_set("0")
            self.show_selected()

    def detect_without_nose(self, path, face_cascade, eye_cascade, mouth_cascade):
        pil = Image.open(path).convert("RGB")
        arr = np.asarray(pil).copy()
        if arr.size == 0:
            raise ValueError("이미지 데이터가 비어 있습니다.")
        gray = cv2.equalizeHist(cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY))
        h,w = gray.shape[:2]
        faces = face_cascade.detectMultiScale(gray, 1.1, 4, minSize=(max(40,w//10),max(40,h//10)))
        if not len(faces):
            return {"file":os.path.basename(path),"width":w,"height":h,"status":"얼굴 미검출",
                    "face":None,"eyes":None,"nose":None,"mouth":None}
        fx,fy,fw,fh=max(faces,key=lambda b:b[2]*b[3])
        upper=gray[fy:fy+int(fh*.62),fx:fx+fw]
        eb=eye_cascade.detectMultiScale(upper,1.08,4,minSize=(max(8,fw//14),max(6,fh//22)))
        centers=sorted([center(b) for b in eb],key=lambda p:p[0])
        eyes=( (fx+centers[0][0],fy+centers[0][1]), (fx+centers[-1][0],fy+centers[-1][1]) ) if len(centers)>=2 else None
        my=int(fh*.48); mr=gray[fy+my:fy+int(fh*.95),fx+int(fw*.12):fx+int(fw*.88)]
        mb=mouth_cascade.detectMultiScale(mr,1.08,5,minSize=(max(10,fw//12),max(5,fh//28)))
        mouth=None
        if len(mb):
            b=max(mb,key=lambda x:x[2]*x[3]); mouth=(fx+int(fw*.12)+b[0]+b[2]/2,fy+my+b[1]+b[3]/2)
        nose=(fx+fw*.5,fy+fh*.53) # 인식값이 아닌 얼굴 영역 비율 추정치
        return {"file":os.path.basename(path),"width":w,"height":h,
                "status":"측정 완료(코는 비율 추정)" if eyes and mouth else "일부 특징 미검출",
                "face":(fx,fy,fw,fh),"eyes":eyes,"nose":nose,"mouth":mouth}

    def show_selected(self, event=None):
        sel = self.tree.selection()
        if not sel:
            return
        idx = int(sel[0])
        result = self.results[idx]
        path = os.path.join(self.current_dir, result["file"])
        im = Image.open(path).convert("RGB")
        draw = ImageDraw.Draw(im)
        if result["face"]:
            x,y,w,h = result["face"]; draw.rectangle((x,y,x+w,y+h), outline="cyan", width=2)
        colors = {"eyes":"lime","nose":"yellow","mouth":"red"}
        for key in ("eyes","nose","mouth"):
            val = result.get(key)
            if val:
                pts = val if key == "eyes" else [val]
                for p in pts:
                    x,y=p; r=max(3,min(im.size)//70)
                    draw.ellipse((x-r,y-r,x+r,y+r),outline=colors[key],width=3)
        maxw,maxh=600,440
        im.thumbnail((maxw,maxh))
        self.preview_photo=ImageTk.PhotoImage(im)
        self.preview.delete("all")
        self.preview.create_image(10,10,anchor="nw",image=self.preview_photo)
        lines=[f"파일: {result['file']}",f"상태: {result['status']}",f"원본 크기: {result['width']} × {result['height']}"]
        if result["face"]:
            fx,fy,fw,fh=result["face"]; lines.append(f"얼굴 영역: x={fx}, y={fy}, 너비={fw}, 높이={fh}")
            for key,label in (("eyes","눈"),("nose","코"),("mouth","입")):
                p=result.get(key)
                if p:
                    if key=="eyes":
                        lines.append(f"{label}: 왼쪽({p[0][0]:.1f},{p[0][1]:.1f}) / 오른쪽({p[1][0]:.1f},{p[1][1]:.1f})")
                    else: lines.append(f"{label}: ({p[0]:.1f},{p[1]:.1f})")
        self.summary.configure(state="normal"); self.summary.delete("1.0","end")
        self.summary.insert("end","\n".join(lines)); self.summary.configure(state="disabled")

    def valid(self):
        return [r for r in self.results if r["face"]]

    def normalized_points(self, r):
        fx,fy,fw,fh=r["face"]
        out={}
        for key in ("eyes","nose","mouth"):
            p=r.get(key)
            if p:
                if key=="eyes":
                    out["left_eye_x"]=(p[0][0]-fx)/fw; out["left_eye_y"]=(p[0][1]-fy)/fh
                    out["right_eye_x"]=(p[1][0]-fx)/fw; out["right_eye_y"]=(p[1][1]-fy)/fh
                    out["eye_distance"]=(p[1][0]-p[0][0])/fw
                else:
                    out[key+"_x"]=(p[0]-fx)/fw; out[key+"_y"]=(p[1]-fy)/fh
        return out

    def update_summary(self):
        valid=self.valid()
        if not valid:
            msg=f"전체 {len(self.results)}장 중 얼굴 영역을 찾은 이미지가 없어."
        else:
            keys={}
            for r in valid:
                for k,v in self.normalized_points(r).items():
                    keys.setdefault(k,[]).append(v)
            msg=f"전체 이미지: {len(self.results)}장\n얼굴 검출: {len(valid)}장\n\n얼굴 영역 기준 평균 위치 (0~1 정규화)"
            labels={"left_eye_x":"왼쪽 눈 X","left_eye_y":"왼쪽 눈 Y","right_eye_x":"오른쪽 눈 X","right_eye_y":"오른쪽 눈 Y",
                    "eye_distance":"눈 사이 거리","nose_x":"코 X","nose_y":"코 Y","mouth_x":"입 X","mouth_y":"입 Y"}
            for k,vals in keys.items():
                msg+=f"\n{labels.get(k,k)}: {sum(vals)/len(vals):.3f} ({len(vals)}개)"
            msg+="\n\n주의: 코 위치가 '비율 추정'으로 표시된 이미지는 자동 인식값이 아니야."
        self.summary.configure(state="normal"); self.summary.delete("1.0","end")
        self.summary.insert("end",msg); self.summary.configure(state="disabled")

    def save_csv(self):
        if not self.results:
            messagebox.showinfo(APP_TITLE,"먼저 측정을 실행해줘."); return
        path=filedialog.asksaveasfilename(title="측정 결과 CSV 저장",defaultextension=".csv",
                                          initialfile="얼굴_눈코입_측정결과.csv",filetypes=[("CSV","*.csv")])
        if not path:return
        columns=["file","status","width","height","face_x","face_y","face_width","face_height",
                 "left_eye_x","left_eye_y","right_eye_x","right_eye_y","eye_distance","nose_x","nose_y","mouth_x","mouth_y"]
        with open(path,"w",newline="",encoding="utf-8-sig") as f:
            writer=csv.DictWriter(f,fieldnames=columns); writer.writeheader()
            for r in self.results:
                row={k:r.get(k,"") for k in ("file","status","width","height")}
                if r["face"]:
                    fx,fy,fw,fh=r["face"]; row.update(face_x=fx,face_y=fy,face_width=fw,face_height=fh)
                    row.update(self.normalized_points(r))
                writer.writerow(row)
        messagebox.showinfo(APP_TITLE,"CSV 저장 완료!\n"+path)

    def save_average(self):
        valid=self.valid()
        if not valid:
            messagebox.showinfo(APP_TITLE,"평균을 계산할 얼굴 이미지가 없어."); return
        path=filedialog.asksaveasfilename(title="평균 위치 이미지 저장",defaultextension=".png",
                                          initialfile="얼굴_평균위치.png",filetypes=[("PNG","*.png")])
        if not path:return
        canvas=Image.new("RGB",(600,600),(238,226,205)); d=ImageDraw.Draw(canvas)
        # 정규화 좌표를 공통 600x600 얼굴 가이드에 투영
        d.ellipse((90,35,510,565),outline=(80,65,55),width=3)
        d.line((300,35,300,565),fill=(190,180,165),width=1)
        keys={}
        for r in valid:
            for k,v in self.normalized_points(r).items(): keys.setdefault(k,[]).append(v)
        def avg(k): return sum(keys[k])/len(keys[k]) if keys.get(k) else None
        def pt(xk,yk):
            x,y=avg(xk),avg(yk)
            return (int(90+(x or .5)*420),int(35+(y or .5)*530))
        for xk,yk in (("left_eye_x","left_eye_y"),("right_eye_x","right_eye_y")):
            p=pt(xk,yk); d.ellipse((p[0]-12,p[1]-7,p[0]+12,p[1]+7),fill=(50,120,70))
        if avg("nose_x") is not None:
            p=pt("nose_x","nose_y"); d.ellipse((p[0]-7,p[1]-7,p[0]+7,p[1]+7),fill=(220,160,30))
        if avg("mouth_x") is not None:
            p=pt("mouth_x","mouth_y"); d.ellipse((p[0]-15,p[1]-5,p[0]+15,p[1]+5),fill=(180,60,60))
        d.text((15,575),f"Average landmark guide / N={len(valid)}",fill=(30,30,30))
        canvas.save(path)
        messagebox.showinfo(APP_TITLE,"평균 위치 이미지 저장 완료!\n"+path)


if __name__ == "__main__":
    root=tk.Tk()
    try:
        app=FaceMeasureApp(root)
    except Exception as e:
        messagebox.showerror(APP_TITLE,"프로그램 초기화 실패:\n"+str(e)+"\n\n명령 프롬프트에서 다음을 설치해줘:\npip install pillow opencv-python")
        root.destroy()
        raise
    root.mainloop()
