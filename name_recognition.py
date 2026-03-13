import cv2
import numpy as np
import easyocr
import os
import pandas as pd

# 1. 환경 설정
reader = easyocr.Reader(['ko'])
INPUT_DIR = "image_input"
OUTPUT_DIR = "results"
if not os.path.exists(OUTPUT_DIR): os.makedirs(OUTPUT_DIR)

# 2. 1학년 1회차 정답지 (원장님 검수 데이터)
ANSWER_KEY = {
    1: 4, 2: 2, 3: 2, 4: 4, 5: 1, 6: 4, 7: 2, 8: 3, 9: 4, 10: 5,
    11: 5, 12: 2, 13: 1, 14: 3, 15: 4, 16: 3, 17: 2, 18: 2, 19: 3, 20: 5
}
SCORE_PER_QUESTION = 5 

def get_anchor_point(img):
    """OMR 테이블의 테두리를 찾아 왼쪽 상단 모서리를 기준점으로 삼습니다."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(blurred, 50, 150)
    
    contours, _ = cv2.findContours(edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    
    for c in contours:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) >= 4:
            x, y, w, h = cv2.boundingRect(approx)
            if w > 500 and h > 500:
                return x, y
    return 127, 475 # 기본값 보정 (test.jpg 기준)

def get_student_answer(img, debug_img, start_x, start_y):
    """특정 문항의 1~5번 선택지 판독"""
    choice_gap = 68 # 선택지 가로 간격 (실측 기반 정밀 교정)
    box_size = 24   # 마킹 확인 영역 크기
    intensities = []
    
    for i in range(5):
        x = start_x + (i * choice_gap)
        y = start_y
        roi = img[y:y+box_size, x:x+box_size]
        
        # 농도 측정 (평균값이 낮을수록 마킹됨)
        avg_intensity = np.mean(roi) if roi.size > 0 else 255
        intensities.append(avg_intensity)
        
        # 디버깅용 빨간 박스
        cv2.rectangle(debug_img, (x, y), (x+box_size, y+box_size), (0, 0, 255), 2)

    chosen_idx = np.argmin(intensities)
    
    # 충분히 어두운지(마킹 여부) 판단 (문턱값 195로 최적화)
    if intensities[chosen_idx] > 195: 
        return 0
    
    # 판독 번호에 초록색 동그라미
    cx, cy = start_x + (chosen_idx * choice_gap), start_y
    cv2.circle(debug_img, (cx + box_size//2, cy + box_size//2), 15, (0, 255, 0), 3)
    
    return chosen_idx + 1

def recognize_answers(img, debug_img):
    """기준점을 찾아 문항별 좌표를 상대적으로 계산합니다."""
    anchor_x, anchor_y = get_anchor_point(img)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    student_answers = {}
    
    # [정밀 교정] 표 시작점에서 문항 1번 동그라미까지의 픽셀 거리 (test.jpg 실측 반영)
    offset_x = 135 # 문항 번호 칸을 피해서 오른쪽으로 이동
    offset_y = 82  # 위쪽 헤더를 피해서 아래로 이동
    line_v_gap = 47.2 # 줄 간격 정밀 조정
    
    # --- 좌측 열 (1~17번) ---
    for q in range(1, 18):
        y_pos = int(anchor_y + offset_y + (q-1) * line_v_gap)
        x_pos = anchor_x + offset_x
        student_answers[q] = get_student_answer(gray, debug_img, x_pos, y_pos)
        
    # --- 우측 열 (18~34번) ---
    for q in range(18, 35):
        y_pos = int(anchor_y + offset_y + (q-18) * line_v_gap)
        x_pos = anchor_x + offset_x + 500 # 좌측 열과 우측 열의 간격
        student_answers[q] = get_student_answer(gray, debug_img, x_pos, y_pos)
        
    return student_answers

def process_grading():
    all_results = []
    image_files = [f for f in os.listdir(INPUT_DIR) if f.lower().endswith(('.jpg', '.jpeg'))]
    
    if not image_files:
        print(f"'{INPUT_DIR}' 폴더에 사진이 없습니다.")
        return

    print(f"총 {len(image_files)}장의 답안지를 정밀 분석 중입니다...")

    for file_name in image_files:
        img_path = os.path.join(INPUT_DIR, file_name)
        img = cv2.imread(img_path)
        if img is None: continue

        debug_img = img.copy()

        # [이름 인식] '이건영' 스티커 위치를 더 좁고 정확하게 조준
        name_roi = img[130:300, 850:1220] 
        name_results = reader.readtext(name_roi)
        
        # 텍스트 추출 및 정제
        detected_text = "".join([res[1] for res in name_results]).replace(" ", "")
        # 불필요한 특수문자 제거 및 '이름' 글자 이후 추출
        if "이름" in detected_text:
            student_name = detected_text.split("이름")[-1].strip("() ")
        else:
            student_name = "".join(filter(str.isalnum, detected_text))
        
        if not student_name: student_name = f"미인식({file_name})"

        # 답안 판독
        answers = recognize_answers(img, debug_img)

        # 채점 로직 (20번까지)
        score = 0
        wrong_questions = []
        res_data = {"이름": student_name, "원점수": 0, "틀린번호": "", "파일명": file_name}

        for q_num in range(1, 21):
            correct_ans = ANSWER_KEY.get(q_num)
            student_ans = answers.get(q_num, 0)
            res_data[f"{q_num}번"] = student_ans
            
            if student_ans == correct_ans:
                score += SCORE_PER_QUESTION
            else:
                wrong_questions.append(str(q_num))

        res_data["원점수"] = score
        res_data["틀린번호"] = ", ".join(wrong_questions)
        all_results.append(res_data)
        
        cv2.imwrite(os.path.join(OUTPUT_DIR, f"debug_{file_name}"), debug_img)
        print(f"✅ {student_name} 학생 판독 완료. 점수: {score}")

    # 엑셀 저장
    df = pd.DataFrame(all_results)
    output_file = os.path.join(OUTPUT_DIR, "Readitude_정밀보정_결과.xlsx")
    df.to_excel(output_file, index=False)
    print(f"\n🚀 작업 완료! '{output_file}' 파일을 확인하세요.")

if __name__ == "__main__":
    process_grading()