"""
Construction Site Hazard Assessment Data → HuggingFace VQA Dataset Converter (v2)

Converts AI Hub '227. Construction Site Hazard Assessment Data' (226,000 images)
into HuggingFace datasets format with MC + open-ended VQA pairs in SFT chat format.

VQA Task Types (8):
  1. safety_judgment          — MC 4-choice: identify the safety violation reason
  2. accident_type_classification — MC 5-choice: classify accident type
  3. hazard_identification    — MC 4-choice + bbox: locate and identify hazard
  4. causal_reasoning         — MC 4-choice: identify the causal mechanism
  5. object_identification    — MC multi-select: identify present/absent objects
  6. equipment_check          — MC 4-choice: assess safety equipment status
  7. situation_description    — Open-ended: describe the scene (for Omission research)
  8. signal_person_prediction — MC 2-choice: is a signal person deployed?

Output: SFT chat format (messages + images) compatible with train_qwen3_5.py

Usage:
    python convert_to_hf_dataset.py
"""

import json
import os
import re
import random
from collections import Counter, defaultdict
from datasets import Dataset, DatasetDict
from tqdm import tqdm

# ============================================================
# Configuration
# ============================================================
DATA_ROOT = "/mnt/nvme0ssd/vlm_con/227.건설 현장 위험 상태 판단 데이터/data"
OUTPUT_DIR = "/mnt/nvme0ssd/vlm_con/hf_constr_v2"

SYSTEM_PROMPT = (
    "You are a construction site safety expert. Analyze the image to identify "
    "safety violations, detect hazards, and assess compliance with construction "
    "safety regulations."
)

random.seed(42)

# ============================================================
# SCENARIO_MAP (105 entries with English translations)
# ============================================================
SCENARIO_MAP = {
    # ── Fall (추락) — Normal ──
    "Y-01": {"accident": "추락", "accident_en": "fall", "process": "비계 공사", "process_en": "scaffolding work",
             "desc": "시스템 비계 작업 발판 설치", "desc_en": "System scaffold work platform properly installed", "is_normal": True},
    "Y-02": {"accident": "추락", "accident_en": "fall", "process": "비계 공사", "process_en": "scaffolding work",
             "desc": "개폐형 발판이 닫혀 있는 상황", "desc_en": "Hinged platform cover is properly closed", "is_normal": True},
    "Y-03": {"accident": "추락", "accident_en": "fall", "process": "개구부 공사", "process_en": "opening work",
             "desc": "개구부 덮개 설치", "desc_en": "Opening cover properly installed", "is_normal": True},
    "Y-04": {"accident": "추락", "accident_en": "fall", "process": "개구부 공사", "process_en": "opening work",
             "desc": "개구부 안전난간 설치", "desc_en": "Safety railing installed at opening", "is_normal": True},
    "Y-05": {"accident": "추락", "accident_en": "fall", "process": "외벽 공사", "process_en": "exterior wall work",
             "desc": "단부에서 안전난간 설치", "desc_en": "Safety railing installed at edge", "is_normal": True},
    "Y-06": {"accident": "추락", "accident_en": "fall", "process": "외벽 공사", "process_en": "exterior wall work",
             "desc": "단부에서 수직 방지망 설치", "desc_en": "Vertical safety net installed at edge", "is_normal": True},
    "Y-07": {"accident": "추락", "accident_en": "fall", "process": "조적,미장,방수공사", "process_en": "masonry/plastering/waterproofing",
             "desc": "이동식 비계 안전난간 설치", "desc_en": "Safety railing installed on mobile scaffold", "is_normal": True},
    "Y-08": {"accident": "추락", "accident_en": "fall", "process": "조적,미장,방수공사", "process_en": "masonry/plastering/waterproofing",
             "desc": "이동식 비계 발판 위 간이 사다리 미설치", "desc_en": "No makeshift ladder on mobile scaffold platform", "is_normal": True},
    "Y-09": {"accident": "추락", "accident_en": "fall", "process": "사다리 공사", "process_en": "ladder work",
             "desc": "사다리 정상 설치", "desc_en": "Ladder properly installed", "is_normal": True},
    "Y-10": {"accident": "추락", "accident_en": "fall", "process": "사다리 공사", "process_en": "ladder work",
             "desc": "작업자가 사다리 최상단 말단에서 작업", "desc_en": "Worker operating at proper ladder position", "is_normal": True},
    # ── Falling object (낙하) — Normal ──
    "Y-11": {"accident": "낙하", "accident_en": "falling object", "process": "비계 공사", "process_en": "scaffolding work",
             "desc": "시스템 비계 위 낙하 위험물 미배치", "desc_en": "No fall-risk objects placed on scaffold", "is_normal": True},
    "Y-12": {"accident": "낙하", "accident_en": "falling object", "process": "비계 공사", "process_en": "scaffolding work",
             "desc": "시스템 비계 상단(또는 하단)만 작업", "desc_en": "Work on single level of scaffold only", "is_normal": True},
    "Y-13": {"accident": "낙하", "accident_en": "falling object", "process": "외벽 공사", "process_en": "exterior wall work",
             "desc": "출입구 방호선반 설치", "desc_en": "Protective canopy installed at entrance", "is_normal": True},
    "Y-14": {"accident": "낙하", "accident_en": "falling object", "process": "외벽 공사", "process_en": "exterior wall work",
             "desc": "낙하물 방지망 설치", "desc_en": "Falling object safety net installed", "is_normal": True},
    "Y-15": {"accident": "낙하", "accident_en": "falling object", "process": "거푸집 공사", "process_en": "formwork",
             "desc": "거푸집 단부 위 적재물 미배치", "desc_en": "No materials stored on formwork edge", "is_normal": True},
    "Y-16": {"accident": "낙하", "accident_en": "falling object", "process": "거푸집 공사", "process_en": "formwork",
             "desc": "거푸집 설치 및 해체 상단(또는 하단)만 작업", "desc_en": "Formwork assembly/disassembly on single level", "is_normal": True},
    "Y-17": {"accident": "낙하", "accident_en": "falling object", "process": "화물 운반", "process_en": "cargo transport",
             "desc": "사다리차 정상 적재", "desc_en": "Ladder truck properly loaded", "is_normal": True},
    "Y-18": {"accident": "낙하", "accident_en": "falling object", "process": "화물 운반", "process_en": "cargo transport",
             "desc": "사다리차 작업 시 신호수 배치", "desc_en": "Signal person deployed during ladder truck operation", "is_normal": True},
    "Y-19": {"accident": "낙하", "accident_en": "falling object", "process": "양중 작업", "process_en": "lifting work",
             "desc": "이동식 크레인 작업 시 신호수 배치", "desc_en": "Signal person deployed during mobile crane operation", "is_normal": True},
    "Y-20": {"accident": "낙하", "accident_en": "falling object", "process": "양중 작업", "process_en": "lifting work",
             "desc": "이동식 크레인 작업 시 철제 인양박스 사용", "desc_en": "Steel lifting box used during mobile crane operation", "is_normal": True},
    # ── Caught-in/between (협착) — Normal ──
    "Y-21": {"accident": "협착", "accident_en": "caught-in/between", "process": "관로 공사", "process_en": "pipeline work",
             "desc": "관로공사 시 신호수 배치", "desc_en": "Signal person deployed during pipeline work", "is_normal": True},
    "Y-22": {"accident": "협착", "accident_en": "caught-in/between", "process": "관로 공사", "process_en": "pipeline work",
             "desc": "굴삭기 자재 양중 시 신호수 배치", "desc_en": "Signal person deployed during excavator lifting", "is_normal": True},
    "Y-23": {"accident": "협착", "accident_en": "caught-in/between", "process": "고소작업대 공사", "process_en": "aerial work platform",
             "desc": "시저형 고소작업대 과상승방지봉 설치높이 준수", "desc_en": "Scissor lift anti-overrise bar at proper height", "is_normal": True},
    "Y-24": {"accident": "협착", "accident_en": "caught-in/between", "process": "고소작업대 공사", "process_en": "aerial work platform",
             "desc": "시저형 고소작업대 위험 반경 외 근로자 작업", "desc_en": "Workers outside scissor lift danger zone", "is_normal": True},
    "Y-25": {"accident": "협착", "accident_en": "caught-in/between", "process": "화물 운반", "process_en": "cargo transport",
             "desc": "덤프 트럭 작업 시 신호수 배치", "desc_en": "Signal person deployed during dump truck operation", "is_normal": True},
    "Y-26": {"accident": "협착", "accident_en": "caught-in/between", "process": "화물 운반", "process_en": "cargo transport",
             "desc": "덤프트럭 위험 반경 외 근로자 작업", "desc_en": "Workers outside dump truck danger zone", "is_normal": True},
    "Y-27": {"accident": "협착", "accident_en": "caught-in/between", "process": "토공사", "process_en": "earthwork",
             "desc": "굴삭기 작업시 신호수 배치", "desc_en": "Signal person deployed during excavator operation", "is_normal": True},
    "Y-28": {"accident": "협착", "accident_en": "caught-in/between", "process": "토공사", "process_en": "earthwork",
             "desc": "굴삭기 수평 위험반경 외 작업", "desc_en": "Work outside excavator horizontal danger zone", "is_normal": True},
    "Y-29": {"accident": "협착", "accident_en": "caught-in/between", "process": "콘크리트 타설", "process_en": "concrete pouring",
             "desc": "레미콘 작업 시 신호수 배치", "desc_en": "Signal person deployed during concrete mixer operation", "is_normal": True},
    "Y-30": {"accident": "협착", "accident_en": "caught-in/between", "process": "콘크리트 타설", "process_en": "concrete pouring",
             "desc": "레미콘 위험반경 외 근로자 작업", "desc_en": "Workers outside concrete mixer danger zone", "is_normal": True},
    # ── Fire (화재) — Normal ──
    "Y-31": {"accident": "화재", "accident_en": "fire", "process": "실내 마감", "process_en": "interior finishing",
             "desc": "실내 마감 작업 시 이동형 환풍기 설치", "desc_en": "Portable ventilator installed during interior finishing", "is_normal": True},
    "Y-32": {"accident": "화재", "accident_en": "fire", "process": "실내 마감", "process_en": "interior finishing",
             "desc": "실내 마감 작업 시 근처 난로 미설치", "desc_en": "No space heater near interior finishing work area", "is_normal": True},
    "Y-33": {"accident": "화재", "accident_en": "fire", "process": "용접 공사", "process_en": "welding work",
             "desc": "용접기 열 소화기 배치", "desc_en": "Fire extinguisher placed near welding machine", "is_normal": True},
    "Y-34": {"accident": "화재", "accident_en": "fire", "process": "용접 공사", "process_en": "welding work",
             "desc": "불연성 자재 열 용접 작업", "desc_en": "Welding near non-flammable materials", "is_normal": True},
    "Y-35": {"accident": "화재", "accident_en": "fire", "process": "기타 공사", "process_en": "other work",
             "desc": "자재야적장 내 난로 설치 시 소화기 배치", "desc_en": "Fire extinguisher placed near heater in material yard", "is_normal": True},
    "Y-36": {"accident": "화재", "accident_en": "fire", "process": "기타 공사", "process_en": "other work",
             "desc": "자재야적장 내 산소절단기 배치 시 소화기 배치", "desc_en": "Fire extinguisher placed near oxy-fuel cutter in material yard", "is_normal": True},
    "Y-37": {"accident": "화재", "accident_en": "fire", "process": "기타 공사", "process_en": "other work",
             "desc": "위험물 저장소 외부 소화기 배치", "desc_en": "Fire extinguisher placed outside hazmat storage", "is_normal": True},
    "Y-38": {"accident": "화재", "accident_en": "fire", "process": "기타 공사", "process_en": "other work",
             "desc": "위험물 저장소 외부 불연성 자재 배치", "desc_en": "Non-flammable materials placed outside hazmat storage", "is_normal": True},
    "Y-39": {"accident": "화재", "accident_en": "fire", "process": "절삭 공사", "process_en": "cutting work",
             "desc": "원형톱 작업 시 소화기 배치(볼티비산방지막)", "desc_en": "Fire extinguisher and spark guard near circular saw", "is_normal": True},
    "Y-40": {"accident": "화재", "accident_en": "fire", "process": "절삭 공사", "process_en": "cutting work",
             "desc": "불연성 자재 열 원형톱 작업", "desc_en": "Circular saw near non-flammable materials", "is_normal": True},
    # ── Collapse/overturn (전도) — Normal ──
    "Y-41": {"accident": "전도", "accident_en": "collapse", "process": "콘크리트 타설", "process_en": "concrete pouring",
             "desc": "동바리 버팀장치 설치", "desc_en": "Shoring brace properly installed", "is_normal": True},
    "Y-42": {"accident": "전도", "accident_en": "collapse", "process": "콘크리트 타설", "process_en": "concrete pouring",
             "desc": "거푸집 버팀장치 설치", "desc_en": "Formwork brace properly installed", "is_normal": True},
    "Y-43": {"accident": "전도", "accident_en": "collapse", "process": "조적,미장,방수공사", "process_en": "masonry/plastering/waterproofing",
             "desc": "말비계 위 자재 및 공구 정상 적치", "desc_en": "Materials properly placed on trestle scaffold", "is_normal": True},
    "Y-44": {"accident": "전도", "accident_en": "collapse", "process": "조적,미장,방수공사", "process_en": "masonry/plastering/waterproofing",
             "desc": "말비계 정상 설치", "desc_en": "Trestle scaffold properly installed", "is_normal": True},
    "Y-45": {"accident": "전도", "accident_en": "collapse", "process": "콘크리트 타설", "process_en": "concrete pouring",
             "desc": "콘크리트 펌프카 안전 장치 설치", "desc_en": "Concrete pump truck safety outriggers deployed", "is_normal": True},
    "Y-46": {"accident": "전도", "accident_en": "collapse", "process": "콘크리트 타설", "process_en": "concrete pouring",
             "desc": "콘크리트 펌프카 작업 시 신호수 배치", "desc_en": "Signal person deployed during concrete pump truck operation", "is_normal": True},
    "Y-47": {"accident": "전도", "accident_en": "collapse", "process": "토공사", "process_en": "earthwork",
             "desc": "오거 크레인 작업 시 안전 장치 설치", "desc_en": "Auger crane safety devices properly installed", "is_normal": True},
    "Y-48": {"accident": "전도", "accident_en": "collapse", "process": "토공사", "process_en": "earthwork",
             "desc": "오거 크레인 작업 시 신호수 배치", "desc_en": "Signal person deployed during auger crane operation", "is_normal": True},
    "Y-49": {"accident": "전도", "accident_en": "collapse", "process": "화물 운반", "process_en": "cargo transport",
             "desc": "지게차 신호수 배치", "desc_en": "Signal person deployed for forklift operation", "is_normal": True},
    "Y-50": {"accident": "전도", "accident_en": "collapse", "process": "화물 운반", "process_en": "cargo transport",
             "desc": "지게차 운전자 시야 미만 자재 적재", "desc_en": "Forklift loaded within operator visibility range", "is_normal": True},
    # ── Fall (추락) — Abnormal ──
    "N-01": {"accident": "추락", "accident_en": "fall", "process": "비계 공사", "process_en": "scaffolding work",
             "desc": "시스템 비계 작업발판 설치 불량", "desc_en": "Improper installation of system scaffold work platform", "is_normal": False},
    "N-02": {"accident": "추락", "accident_en": "fall", "process": "비계 공사", "process_en": "scaffolding work",
             "desc": "개폐형 발판이 열려 있는 상황", "desc_en": "Hinged platform cover left open", "is_normal": False},
    "N-03": {"accident": "추락", "accident_en": "fall", "process": "개구부 공사", "process_en": "opening work",
             "desc": "개구부 덮개 설치 불량", "desc_en": "Improper opening cover installation", "is_normal": False},
    "N-04": {"accident": "추락", "accident_en": "fall", "process": "개구부 공사", "process_en": "opening work",
             "desc": "개구부 안전난간 설치 불량", "desc_en": "Defective safety railing at opening", "is_normal": False},
    "N-05": {"accident": "추락", "accident_en": "fall", "process": "외벽 공사", "process_en": "exterior wall work",
             "desc": "단부에서 안전난간 설치 불량", "desc_en": "Defective safety railing at edge", "is_normal": False},
    "N-06": {"accident": "추락", "accident_en": "fall", "process": "외벽 공사", "process_en": "exterior wall work",
             "desc": "단부에서 수직 방지망 설치 불량", "desc_en": "Defective vertical safety net at edge", "is_normal": False},
    "N-07": {"accident": "추락", "accident_en": "fall", "process": "조적,미장,방수공사", "process_en": "masonry/plastering/waterproofing",
             "desc": "이동식 비계 안전난간 설치 불량", "desc_en": "Defective safety railing on mobile scaffold", "is_normal": False},
    "N-08": {"accident": "추락", "accident_en": "fall", "process": "조적,미장,방수공사", "process_en": "masonry/plastering/waterproofing",
             "desc": "이동식 비계 발판위 간이 사다리 설치", "desc_en": "Makeshift ladder placed on mobile scaffold platform", "is_normal": False},
    "N-09": {"accident": "추락", "accident_en": "fall", "process": "사다리 공사", "process_en": "ladder work",
             "desc": "사다리 적재물 위 설치", "desc_en": "Ladder placed on stacked materials", "is_normal": False},
    "N-10": {"accident": "추락", "accident_en": "fall", "process": "사다리 공사", "process_en": "ladder work",
             "desc": "사다리 최상단에서 작업", "desc_en": "Worker operating at top rung of ladder", "is_normal": False},
    # ── Falling object (낙하) — Abnormal ──
    "N-11": {"accident": "낙하", "accident_en": "falling object", "process": "비계 공사", "process_en": "scaffolding work",
             "desc": "시스템 비계 위 낙하 위험물 배치", "desc_en": "Fall-risk objects placed on scaffold", "is_normal": False},
    "N-12": {"accident": "낙하", "accident_en": "falling object", "process": "비계 공사", "process_en": "scaffolding work",
             "desc": "시스템 비계 상하 위치 동시작업(2인 작업)", "desc_en": "Simultaneous work on upper and lower scaffold levels", "is_normal": False},
    "N-13": {"accident": "낙하", "accident_en": "falling object", "process": "외벽 공사", "process_en": "exterior wall work",
             "desc": "출입구 방호선반 설치 불량", "desc_en": "Defective protective canopy at entrance", "is_normal": False},
    "N-14": {"accident": "낙하", "accident_en": "falling object", "process": "외벽 공사", "process_en": "exterior wall work",
             "desc": "낙하물 방지망 설치 불량", "desc_en": "Defective falling object safety net", "is_normal": False},
    "N-15": {"accident": "낙하", "accident_en": "falling object", "process": "거푸집 공사", "process_en": "formwork",
             "desc": "거푸집 단부 위 적재물 배치", "desc_en": "Materials stored on formwork edge", "is_normal": False},
    "N-16": {"accident": "낙하", "accident_en": "falling object", "process": "거푸집 공사", "process_en": "formwork",
             "desc": "거푸집 설치 및 해체 상하 위치 동시작업(2인 작업)", "desc_en": "Simultaneous formwork work on upper and lower levels", "is_normal": False},
    "N-17": {"accident": "낙하", "accident_en": "falling object", "process": "화물 운반", "process_en": "cargo transport",
             "desc": "사다리차 비정상 과적재", "desc_en": "Ladder truck overloaded beyond capacity", "is_normal": False},
    "N-18": {"accident": "낙하", "accident_en": "falling object", "process": "화물 운반", "process_en": "cargo transport",
             "desc": "사다리차 작업 시 신호수 미배치", "desc_en": "No signal person during ladder truck operation", "is_normal": False},
    "N-19": {"accident": "낙하", "accident_en": "falling object", "process": "양중 작업", "process_en": "lifting work",
             "desc": "이동식 크레인 작업 시 신호수 미배치", "desc_en": "No signal person during mobile crane operation", "is_normal": False},
    "N-20": {"accident": "낙하", "accident_en": "falling object", "process": "양중 작업", "process_en": "lifting work",
             "desc": "이동식 크레인 작업 시 철제 인양박스 미사용", "desc_en": "No steel lifting box used during mobile crane operation", "is_normal": False},
    # ── Caught-in/between (협착) — Abnormal ──
    "N-21": {"accident": "협착", "accident_en": "caught-in/between", "process": "관로 공사", "process_en": "pipeline work",
             "desc": "관로공사 시 신호수 미배치", "desc_en": "No signal person during pipeline work", "is_normal": False},
    "N-22": {"accident": "협착", "accident_en": "caught-in/between", "process": "관로 공사", "process_en": "pipeline work",
             "desc": "굴삭기 자재 양중 시 신호수 미배치", "desc_en": "No signal person during excavator lifting", "is_normal": False},
    "N-23": {"accident": "협착", "accident_en": "caught-in/between", "process": "고소작업대 공사", "process_en": "aerial work platform",
             "desc": "시저형 고소작업대 과상승방지봉 설치높이 미준수", "desc_en": "Scissor lift anti-overrise bar at improper height", "is_normal": False},
    "N-24": {"accident": "협착", "accident_en": "caught-in/between", "process": "고소작업대 공사", "process_en": "aerial work platform",
             "desc": "고소작업대 위험 반경 내 근로자 작업", "desc_en": "Workers inside aerial work platform danger zone", "is_normal": False},
    "N-25": {"accident": "협착", "accident_en": "caught-in/between", "process": "화물 운반", "process_en": "cargo transport",
             "desc": "덤프 트럭 작업 시 신호수 미배치", "desc_en": "No signal person during dump truck operation", "is_normal": False},
    "N-26": {"accident": "협착", "accident_en": "caught-in/between", "process": "화물 운반", "process_en": "cargo transport",
             "desc": "덤프트럭 위험 반경 내 근로자 작업", "desc_en": "Workers inside dump truck danger zone", "is_normal": False},
    "N-27": {"accident": "협착", "accident_en": "caught-in/between", "process": "토공사", "process_en": "earthwork",
             "desc": "굴삭기 작업시 신호수 미배치", "desc_en": "No signal person during excavator operation", "is_normal": False},
    "N-28": {"accident": "협착", "accident_en": "caught-in/between", "process": "토공사", "process_en": "earthwork",
             "desc": "굴삭기 수평 위험반경 내 작업", "desc_en": "Work inside excavator horizontal danger zone", "is_normal": False},
    "N-29": {"accident": "협착", "accident_en": "caught-in/between", "process": "콘크리트 타설", "process_en": "concrete pouring",
             "desc": "레미콘 작업 시 신호수 미배치", "desc_en": "No signal person during concrete mixer operation", "is_normal": False},
    "N-30": {"accident": "협착", "accident_en": "caught-in/between", "process": "콘크리트 타설", "process_en": "concrete pouring",
             "desc": "레미콘 위험반경 내 근로자 작업", "desc_en": "Workers inside concrete mixer danger zone", "is_normal": False},
    # ── Fire (화재) — Abnormal ──
    "N-31": {"accident": "화재", "accident_en": "fire", "process": "실내 마감", "process_en": "interior finishing",
             "desc": "실내 마감 작업 시 이동형 환풍기 미설치", "desc_en": "No portable ventilator during interior finishing", "is_normal": False},
    "N-32": {"accident": "화재", "accident_en": "fire", "process": "실내 마감", "process_en": "interior finishing",
             "desc": "실내 마감 작업 시 근처 난로 설치", "desc_en": "Space heater placed near interior finishing work area", "is_normal": False},
    "N-33": {"accident": "화재", "accident_en": "fire", "process": "용접 공사", "process_en": "welding work",
             "desc": "용접기 열 소화기 미배치", "desc_en": "No fire extinguisher near welding machine", "is_normal": False},
    "N-34": {"accident": "화재", "accident_en": "fire", "process": "용접 공사", "process_en": "welding work",
             "desc": "인화성 자재 열 용접 작업", "desc_en": "Welding near flammable materials", "is_normal": False},
    "N-35": {"accident": "화재", "accident_en": "fire", "process": "기타 공사", "process_en": "other work",
             "desc": "자재야적장 내 난로 설치 시 소화기 미배치", "desc_en": "No fire extinguisher near heater in material yard", "is_normal": False},
    "N-36": {"accident": "화재", "accident_en": "fire", "process": "기타 공사", "process_en": "other work",
             "desc": "자재야적장 내 산소절단기 배치 시 소화기 미배치", "desc_en": "No fire extinguisher near oxy-fuel cutter in material yard", "is_normal": False},
    "N-37": {"accident": "화재", "accident_en": "fire", "process": "기타 공사", "process_en": "other work",
             "desc": "위험물 저장소 외부 소화기 미배치", "desc_en": "No fire extinguisher outside hazmat storage", "is_normal": False},
    "N-38": {"accident": "화재", "accident_en": "fire", "process": "기타 공사", "process_en": "other work",
             "desc": "위험물 저장소 외부 인화성 자재 배치", "desc_en": "Flammable materials placed outside hazmat storage", "is_normal": False},
    "N-39": {"accident": "화재", "accident_en": "fire", "process": "절삭 공사", "process_en": "cutting work",
             "desc": "원형톱 작업시 소화기 미배치(볼티비산방지막)", "desc_en": "No fire extinguisher or spark guard near circular saw", "is_normal": False},
    "N-40": {"accident": "화재", "accident_en": "fire", "process": "절삭 공사", "process_en": "cutting work",
             "desc": "원형톱 작업시 인화성 자재 배치", "desc_en": "Flammable materials placed near circular saw", "is_normal": False},
    # ── Collapse/overturn (전도) — Abnormal ──
    "N-41": {"accident": "전도", "accident_en": "collapse", "process": "콘크리트 타설", "process_en": "concrete pouring",
             "desc": "동바리 버팀장치 설치 불량", "desc_en": "Defective shoring brace installation", "is_normal": False},
    "N-42": {"accident": "전도", "accident_en": "collapse", "process": "콘크리트 타설", "process_en": "concrete pouring",
             "desc": "거푸집 버팀장치 설치 불량", "desc_en": "Defective formwork brace installation", "is_normal": False},
    "N-43": {"accident": "전도", "accident_en": "collapse", "process": "조적,미장,방수공사", "process_en": "masonry/plastering/waterproofing",
             "desc": "말비계 위 적재물 끝단 적치", "desc_en": "Materials placed at edge of trestle scaffold", "is_normal": False},
    "N-44": {"accident": "전도", "accident_en": "collapse", "process": "조적,미장,방수공사", "process_en": "masonry/plastering/waterproofing",
             "desc": "말비계 적재물 위 설치", "desc_en": "Trestle scaffold placed on stacked materials", "is_normal": False},
    "N-45": {"accident": "전도", "accident_en": "collapse", "process": "콘크리트 타설", "process_en": "concrete pouring",
             "desc": "콘크리트 펌프카 안전 장치 불량", "desc_en": "Defective concrete pump truck safety outriggers", "is_normal": False},
    "N-46": {"accident": "전도", "accident_en": "collapse", "process": "콘크리트 타설", "process_en": "concrete pouring",
             "desc": "콘크리트 펌프카 작업 시 신호수 미배치", "desc_en": "No signal person during concrete pump truck operation", "is_normal": False},
    "N-47": {"accident": "전도", "accident_en": "collapse", "process": "토공사", "process_en": "earthwork",
             "desc": "오거 크레인 작업 시 안전 장치 불량", "desc_en": "Defective auger crane safety devices", "is_normal": False},
    "N-48": {"accident": "전도", "accident_en": "collapse", "process": "토공사", "process_en": "earthwork",
             "desc": "오거 크레인 작업시 신호수 미배치", "desc_en": "No signal person during auger crane operation", "is_normal": False},
    "N-49": {"accident": "전도", "accident_en": "collapse", "process": "화물 운반", "process_en": "cargo transport",
             "desc": "지게차 신호수 미배치", "desc_en": "No signal person for forklift operation", "is_normal": False},
    "N-50": {"accident": "전도", "accident_en": "collapse", "process": "화물 운반", "process_en": "cargo transport",
             "desc": "지게차 운전자 시야 초과 자재 과적재", "desc_en": "Forklift overloaded beyond operator visibility", "is_normal": False},
    # ── Caution-required work (주의요망) ──
    "C-01": {"accident": "주의요망", "accident_en": "caution-required", "process": "양중 작업", "process_en": "lifting work",
             "desc": "타워크레인 양중 작업", "desc_en": "Tower crane lifting operation", "is_normal": None},
    "C-02": {"accident": "주의요망", "accident_en": "caution-required", "process": "토공사", "process_en": "earthwork",
             "desc": "롤러 차량 작업", "desc_en": "Roller vehicle operation", "is_normal": None},
    "C-03": {"accident": "주의요망", "accident_en": "caution-required", "process": "화물 운반", "process_en": "cargo transport",
             "desc": "상하차 하역 작업", "desc_en": "Loading and unloading operation", "is_normal": None},
    "C-04": {"accident": "주의요망", "accident_en": "caution-required", "process": "조적,미장,방수공사", "process_en": "masonry/plastering/waterproofing",
             "desc": "방수 작업(페인트 작업)", "desc_en": "Waterproofing (painting) work", "is_normal": None},
    "C-05": {"accident": "주의요망", "accident_en": "caution-required", "process": "토공사", "process_en": "earthwork",
             "desc": "항타기 작업", "desc_en": "Pile driver operation", "is_normal": None},
}

# ============================================================
# Object class map (73 entries) — English translations
# ============================================================
OBJECT_CLASS_MAP = {
    "WO-01": ("작업자", "worker"), "WO-02": ("신호수", "signal person"), "WO-03": ("사다리", "ladder"),
    "WO-04": ("안전 난간이 설치된 이동식 비계", "mobile scaffold with safety railing"),
    "WO-05": ("안전 난간이 설치되지 않은 이동식 비계", "mobile scaffold without safety railing"),
    "WO-06": ("레미콘", "concrete mixer truck"), "WO-07": ("굴삭기", "excavator"),
    "WO-08": ("전도방지대가 설치된 이동식 크레인", "mobile crane with outriggers"),
    "WO-09": ("과상승방지봉이 미설치된 시저형 고소작업대", "scissor lift without anti-overrise bar"),
    "WO-10": ("과상승방지봉이 설치된 시저형 고소작업대", "scissor lift with anti-overrise bar"),
    "WO-11": ("말비계", "trestle scaffold"),
    "WO-12": ("전도 방지대가 설치된 콘크리트 펌프카", "concrete pump truck with outriggers"),
    "WO-13": ("전도 방지대가 미설치된 콘크리트 펌프카", "concrete pump truck without outriggers"),
    "WO-14": ("지게차", "forklift"), "WO-15": ("덤프트럭", "dump truck"),
    "WO-16": ("항타기", "pile driver"), "WO-17": ("롤러", "roller"),
    "WO-18": ("타워크레인", "tower crane"),
    "WO-19": ("전도방지대가 설치된 사다리차", "ladder truck with outriggers"),
    "WO-20": ("전도방지대가 설치된 오거크레인", "auger crane with outriggers"),
    "WO-21": ("전도방지대가 미설치된 오거크레인", "auger crane without outriggers"),
    "WO-22": ("화물트럭", "cargo truck"), "WO-23": ("용접면을 쓴 작업자", "worker with welding mask"),
    "SO-01": ("개구부 안전난간", "opening safety railing"),
    "SO-02": ("안전 난간이 설치된 단부", "edge with safety railing"),
    "SO-03": ("정상 작업발판", "proper work platform"), "SO-04": ("비정상 작업발판", "defective work platform"),
    "SO-05": ("해치가 닫혀 있는 개폐형 작업발판", "hinged platform with closed hatch"),
    "SO-06": ("해치가 열려 있는 개폐형 작업발판", "hinged platform with open hatch"),
    "SO-07": ("개구부 덮개", "opening cover"), "SO-08": ("수직방지망", "vertical safety net"),
    "SO-09": ("낙하물방지망", "falling object safety net"),
    "SO-11": ("출입구 방호선반", "entrance protective canopy"), "SO-12": ("거푸집", "formwork"),
    "SO-13": ("쐐기목이 미설치된 동바리 받침판", "shoring base plate without wedge"),
    "SO-14": ("안전 난간이 미설치된 단부", "edge without safety railing"),
    "SO-15": ("쐐기목이 미설치된 버팀대", "brace without wedge"),
    "SO-16": ("쐐기목이 설치된 버팀대", "brace with wedge"),
    "SO-17": ("쐐기목이 설치된 동바리 받침판", "shoring base plate with wedge"),
    "SO-18": ("낙하물 방지망 설치 미흡", "inadequate falling object net"),
    "SO-19": ("개구부 덮개 미흡", "inadequate opening cover"), "SO-20": ("볼티비산방지막", "spark guard"),
    "SO-21": ("우레탄 폼건", "urethane foam gun"), "SO-22": ("에어 스프레이건", "air spray gun"),
    "SO-23": ("산소절단기", "oxy-fuel cutter"), "SO-24": ("용접기", "welding machine"),
    "SO-25": ("원형톱", "circular saw"), "SO-26": ("공구박스", "tool box"),
    "SO-27": ("롤러 브러쉬", "roller brush"), "SO-28": ("불꽃이 발생하는 원형톱", "sparking circular saw"),
    "SO-30": ("페인트 통", "paint can"), "SO-31": ("시멘트 포대", "cement bag"),
    "SO-32": ("단열재", "insulation material"), "SO-33": ("관", "pipe"), "SO-34": ("벽돌", "brick"),
    "SO-35": ("PE 안전 펜스", "PE safety fence"), "SO-36": ("고체 연료", "solid fuel"),
    "SO-37": ("철제 인양박스", "steel lifting box"), "SO-38": ("항공마대", "bulk bag"),
    "SO-39": ("이동형 환풍기", "portable ventilator"), "SO-40": ("소화기", "fire extinguisher"),
    "SO-41": ("라바콘", "traffic cone"), "SO-42": ("유도봉", "guide baton"),
    "SO-43": ("방독면", "gas mask"), "SO-44": ("가스경보기", "gas detector"),
    "SO-45": ("타포린형 안전표지판", "tarpaulin safety sign"),
    "SO-46": ("위험테이프", "hazard tape"), "SO-47": ("밴딩형 가림막 펜스", "banding barrier fence"),
    "DO-01": ("위험물 저장소", "hazmat storage"), "DO-02": ("수직방지망 설치 불량인 갱폼", "gang form with defective net"),
    "DO-03": ("개구부", "opening"), "DO-04": ("출입구", "entrance"), "DO-06": ("방수 페인트", "waterproof paint"),
}

ITEM_ID_MAP = {"TYO": "정형", "ATO": "비정형"}

# ============================================================
# CAUSE_REASON — 50 scenario-specific causal mechanism phrases
# ============================================================
CAUSE_REASON = {
    "N-01": "the unsecured platform can collapse under worker weight",
    "N-02": "the open hinged cover creates an unprotected fall opening",
    "N-03": "the improperly installed cover may shift, exposing the opening below",
    "N-04": "the defective guardrail cannot prevent workers from falling off the edge",
    "N-05": "the faulty edge railing provides no fall protection at height",
    "N-06": "the defective vertical net fails to catch falling workers at the edge",
    "N-07": "the missing railing on mobile scaffold leaves workers unprotected at height",
    "N-08": "the makeshift ladder on the scaffold platform is unstable and can tip over",
    "N-09": "the ladder on stacked materials has an unstable base that can shift or collapse",
    "N-10": "standing on the top rung eliminates handhold support and increases fall risk",
    "N-11": "loose objects on the scaffold can fall onto workers below",
    "N-12": "simultaneous upper/lower work exposes lower workers to dropped tools and materials",
    "N-13": "the defective canopy cannot deflect falling debris from the entrance",
    "N-14": "the defective net cannot catch falling objects from upper floors",
    "N-15": "materials at the formwork edge can be knocked off onto workers below",
    "N-16": "simultaneous upper/lower formwork work risks material drops on lower workers",
    "N-17": "overloading beyond capacity can cause load shift and objects falling during transport",
    "N-18": "without a signal person, the operator cannot see blind spots where objects may fall",
    "N-19": "without a signal person, the crane operator risks dropping loads on unseen workers",
    "N-20": "without a steel lifting box, loose materials can fall during crane transport",
    "N-21": "without a signal person, workers may enter the excavator swing path during pipeline work",
    "N-22": "without a signal person, workers may stand under suspended loads during excavator lifting",
    "N-23": "the anti-overrise bar at wrong height allows the platform to rise into overhead structures",
    "N-24": "workers inside the platform swing radius can be struck by the moving platform",
    "N-25": "without a signal person, workers may enter the dump truck reversing path",
    "N-26": "workers inside the dump truck operating area risk being struck during maneuvering",
    "N-27": "without a signal person, workers may enter the excavator swing radius during digging",
    "N-28": "working inside the excavator's horizontal reach risks being struck by the boom or bucket",
    "N-29": "without a signal person, workers may be caught between the mixer truck and structures",
    "N-30": "workers inside the mixer operating zone risk being pinned by the rotating drum or truck",
    "N-31": "without ventilation, flammable vapor buildup from finishing materials creates ignition risk",
    "N-32": "the space heater near combustible finishing materials is an ignition source",
    "N-33": "sparks and slag from welding without a nearby extinguisher allow fires to spread",
    "N-34": "welding sparks in contact with flammable materials can cause rapid fire spread",
    "N-35": "a heater in the material yard without an extinguisher risks uncontrolled fire in stored goods",
    "N-36": "the oxy-fuel cutter without a nearby extinguisher risks fire from cutting sparks in stored materials",
    "N-37": "hazmat storage without an external extinguisher delays fire response for chemical fires",
    "N-38": "flammable materials near hazmat storage combine fuel sources, escalating fire severity",
    "N-39": "circular saw sparks without extinguisher or spark guard allow fire ignition of nearby materials",
    "N-40": "saw sparks contacting nearby flammable materials can cause rapid fire spread",
    "N-41": "the defective shoring brace cannot resist lateral loads, risking structural collapse",
    "N-42": "the defective formwork brace may buckle under concrete weight, causing form collapse",
    "N-43": "materials at the scaffold edge create an eccentric load that can tip the scaffold over",
    "N-44": "the scaffold on stacked materials has an elevated and unstable center of gravity",
    "N-45": "defective outriggers cannot stabilize the pump truck against boom reaction forces",
    "N-46": "without a signal person, nearby workers may be struck if the pump truck tips",
    "N-47": "defective safety devices cannot prevent the auger crane from tipping during drilling",
    "N-48": "without a signal person, workers may enter the crane tip-over zone during operation",
    "N-49": "without a signal person, the forklift operator cannot see pedestrians in blind spots",
    "N-50": "overloaded cargo above sight line blocks operator vision, risking collision and tip-over",
}

# ============================================================
# Signal person scenario sets
# ============================================================
SIGNAL_PERSON_PRESENT = {"Y-18", "Y-19", "Y-21", "Y-22", "Y-25", "Y-27", "Y-29", "Y-46", "Y-48", "Y-49"}
SIGNAL_PERSON_ABSENT = {"N-18", "N-19", "N-21", "N-22", "N-25", "N-27", "N-29", "N-46", "N-48", "N-49"}
SIGNAL_PERSON_ALL = SIGNAL_PERSON_PRESENT | SIGNAL_PERSON_ABSENT

# Accident types for 5-choice classification (excluding 주의요망)
ACCIDENT_TYPES_EN = ["fall", "falling object", "caught-in/between", "fire", "collapse"]

# ============================================================
# Pre-computed distractor pools (built at module load)
# ============================================================
def _build_distractor_pools():
    by_accident = defaultdict(list)
    yn_pairs = {}
    by_process = defaultdict(list)
    yn_scenarios = []

    for sid, s in SCENARIO_MAP.items():
        by_accident[s["accident"]].append(sid)
        by_process[s["process"]].append(sid)
        if sid.startswith(("Y-", "N-")):
            yn_scenarios.append(sid)

    # Build Y-N pairs: Y-01 <-> N-01, Y-02 <-> N-02, ...
    for i in range(1, 51):
        y_id = f"Y-{i:02d}"
        n_id = f"N-{i:02d}"
        if y_id in SCENARIO_MAP and n_id in SCENARIO_MAP:
            yn_pairs[y_id] = n_id
            yn_pairs[n_id] = y_id

    return {
        "by_accident": dict(by_accident),
        "yn_pairs": yn_pairs,
        "by_process": dict(by_process),
        "c_series_pool": yn_scenarios,
    }

DISTRACTOR_POOLS = _build_distractor_pools()


# ============================================================
# Helper functions
# ============================================================

def format_sft_record(image_path: str, task_type: str, question: str, answer: str,
                      metadata: dict) -> dict:
    """Convert VQA output into SFT chat format for train_qwen3_5.py.

    MC tasks: answer is single letter (A/B/C/D/E)
    Open-ended tasks: answer is free text
    Image uses TRL placeholder format: {"type": "image"} (NOT inference format).
    """
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": question},
        ]},
        {"role": "assistant", "content": answer},
    ]
    record = {
        "messages": json.dumps(messages, ensure_ascii=False),
        "images": image_path,
        "task_type": task_type,
    }
    for k, v in metadata.items():
        if isinstance(v, (list, dict)):
            record[k] = json.dumps(v, ensure_ascii=False)
        else:
            record[k] = v
    return record


def format_bbox_qwen(label: str, bbox: list) -> str:
    """Format bbox in Qwen native grounding token format."""
    x1, y1, x2, y2 = bbox
    return f"<|object_ref_start|>{label}<|object_ref_end|><|box_start|>({x1},{y1}),({x2},{y2})<|box_end|>"


def polygon_centroid(polygon_points: list) -> tuple:
    """Extract centroid from polygon coordinates, normalized to [0, 1000].

    AI Hub 227 stores polygons as flat lists: [x1, y1, x2, y2, ...].
    """
    if not polygon_points or len(polygon_points) < 4:
        return None
    xs = polygon_points[0::2]  # even indices = x
    ys = polygon_points[1::2]  # odd indices = y
    if not xs:
        return None
    cx = max(0, min(1000, round(sum(xs) / len(xs) / 1920 * 1000)))
    cy = max(0, min(1000, round(sum(ys) / len(ys) / 1080 * 1000)))
    return (cx, cy)


def parse_folder_name(folder_name: str) -> dict:
    match = re.match(r"[TV][SL]_5대사고유형_(.+?)_(정상|비정상)_([NY]-\d+)", folder_name)
    if match:
        return {"major_category": "5대사고유형", "sub_category": match.group(1),
                "status": match.group(2), "situation_id": match.group(3)}
    match = re.match(r"[TV][SL]_안전보조장비_(SO-\d+)", folder_name)
    if match:
        return {"major_category": "안전보조장비", "sub_category": "안전보조장비",
                "status": "해당없음", "situation_id": match.group(1)}
    match = re.match(r"[TV][SL]_주의요망작업_(C-\d+)", folder_name)
    if match:
        return {"major_category": "주의요망작업", "sub_category": "주의요망작업",
                "status": "해당없음", "situation_id": match.group(1)}
    return {"major_category": "기타", "sub_category": "기타", "status": "기타", "situation_id": "unknown"}


def parse_annotations(annotations: list) -> dict:
    """Parse bbox and polygon annotations. Returns ALL bboxes (not just first)."""
    bboxes, objects_detected = [], []

    for ann in annotations:
        class_id = ann.get("class_ID", "")
        ann_type = ann.get("type", "")
        item_id = ann.get("item_ID", "none")
        value = ann.get("value", [])
        obj_tuple = OBJECT_CLASS_MAP.get(class_id, (class_id, class_id))
        obj_name_ko = obj_tuple[0] if isinstance(obj_tuple, tuple) else obj_tuple
        obj_name_en = obj_tuple[1] if isinstance(obj_tuple, tuple) else obj_tuple

        if ann_type == "bbox" and len(value) >= 4:
            x, y, w, h = value[0], value[1], value[2], value[3]
            x1 = max(0, round(x / 1920 * 1000))
            y1 = max(0, round(y / 1080 * 1000))
            x2 = min(1000, round((x + w) / 1920 * 1000))
            y2 = min(1000, round((y + h) / 1080 * 1000))
            bboxes.append({"class_id": class_id, "label_en": obj_name_en, "bbox": [x1, y1, x2, y2]})
        elif ann_type == "polygon":
            centroid = polygon_centroid(value)
            objects_detected.append({
                "class_id": class_id, "label_en": obj_name_en,
                "item_id": item_id, "centroid": centroid,
            })

    return {"bboxes": bboxes, "objects": objects_detected}


# ============================================================
# Distractor Engine
# ============================================================

def distractor_same_accident(scenario_id: str, n: int = 3) -> list:
    """Get distractors from same accident type (hardest — forces visual discrimination)."""
    accident = SCENARIO_MAP[scenario_id]["accident"]
    pool = DISTRACTOR_POOLS["by_accident"].get(accident, [])
    candidates = [s for s in pool if s != scenario_id]
    return random.sample(candidates, min(n, len(candidates)))


def distractor_yn_pair(scenario_id: str) -> str | None:
    """Get the Y-N pair counterpart (tests normal/abnormal distinction)."""
    return DISTRACTOR_POOLS["yn_pairs"].get(scenario_id)


def distractor_diff_accident(scenario_id: str, n: int = 2) -> list:
    """Get distractors from different accident types (easiest — baseline)."""
    accident = SCENARIO_MAP[scenario_id]["accident"]
    candidates = [sid for sid, s in SCENARIO_MAP.items()
                  if s["accident"] != accident and sid.startswith(("Y-", "N-"))]
    return random.sample(candidates, min(n, len(candidates)))


def select_distractors(scenario_id: str, n: int = 3) -> list:
    """Select n distractor scenario IDs using weighted strategy mix.

    For C-series (주의요망): cross-accident-type distractors from Y/N pool.
    For Y/N series: prioritize same-accident > Y-N pair > different-accident.
    """
    scenario = SCENARIO_MAP[scenario_id]

    if scenario["accident"] == "주의요망":
        pool = DISTRACTOR_POOLS["c_series_pool"]
        candidates = [s for s in pool if s != scenario_id]
        return random.sample(candidates, min(n, len(candidates)))

    result = []
    # Strategy 1: same accident type (hardest)
    same = distractor_same_accident(scenario_id, n=2)
    result.extend(same)

    # Strategy 2: Y-N pair
    if len(result) < n:
        pair = distractor_yn_pair(scenario_id)
        if pair and pair not in result:
            result.append(pair)

    # Strategy 3: different accident type (fill remaining)
    if len(result) < n:
        diff = distractor_diff_accident(scenario_id, n=(n - len(result) + 2))
        for d in diff:
            if d not in result and d != scenario_id:
                result.append(d)
            if len(result) >= n:
                break

    return result[:n]


def distractor_objects(present_class_ids: set, n: int = 3) -> list:
    """Select plausible but absent object class IDs as distractors."""
    all_ids = set(OBJECT_CLASS_MAP.keys())
    absent = list(all_ids - present_class_ids)
    return random.sample(absent, min(n, len(absent)))


def validate_distractor_coverage():
    """Verify all 105 scenarios have >= 3 unique distractors. Blocks VQA generation on failure."""
    issues = []
    for scenario_id in SCENARIO_MAP:
        try:
            distractors = select_distractors(scenario_id, n=3)
            if len(distractors) < 3:
                issues.append(f"{scenario_id}: only {len(distractors)} distractors")
            if scenario_id in distractors:
                issues.append(f"{scenario_id}: correct answer in distractor pool")
        except Exception as e:
            issues.append(f"{scenario_id}: {e}")

    if issues:
        raise ValueError(f"Distractor coverage failures:\n" + "\n".join(issues))
    print(f"  Distractor coverage validated: all {len(SCENARIO_MAP)} scenarios have >= 3 unique distractors")


# ============================================================
# VQA Generator — 8 task types
# ============================================================

def build_causal_text(scenario_id: str) -> str:
    """Build causal explanation from scenario metadata + mechanism phrase."""
    s = SCENARIO_MAP[scenario_id]
    reason = CAUSE_REASON.get(scenario_id, "this situation poses a safety risk")
    return f"{s['desc_en']} — {reason}"


def generate_vqa(parsed_anns: dict, scenario: dict, scenario_id: str,
                 folder_info: dict, raw_info: dict, img_path: str) -> list[dict]:
    """Generate MC + open-ended VQA records in SFT chat format."""
    records = []
    is_normal = scenario.get("is_normal")
    accident_en = scenario.get("accident_en", "")
    process_en = scenario.get("process_en", "")
    desc_en = scenario.get("desc_en", "")
    bboxes = parsed_anns["bboxes"]
    objects = parsed_anns["objects"]
    major_cat = folder_info["major_category"]

    obj_names_en = list(dict.fromkeys(o["label_en"] for o in objects))
    obj_str = ", ".join(obj_names_en) if obj_names_en else "no clearly identified objects"
    present_class_ids = set(o["class_id"] for o in objects)

    base_meta = {
        "situation_id": scenario_id,
        "is_normal": is_normal,
        "accident_type": scenario.get("accident", ""),
        "accident_type_en": accident_en,
        "process_en": process_en,
        "num_objects": len(objects),
        "num_bboxes": len(bboxes),
    }

    # ── 1. Safety Judgment (MC 4-choice) — 5대사고유형 only ──
    if major_cat == "5대사고유형":
        q_text = random.choice([
            "What is the safety status of this construction site?",
            "Assess the safety compliance at this work site.",
            "Is there a safety violation at this construction site?",
        ])

        correct = desc_en
        distractor_ids = select_distractors(scenario_id, n=3)
        distractors = [SCENARIO_MAP[d]["desc_en"] for d in distractor_ids]
        choices = [correct] + distractors
        random.shuffle(choices)
        correct_idx = choices.index(correct)

        q_with_choices = q_text + "\n" + "\n".join(f"{chr(65+i)}) {c}" for i, c in enumerate(choices))
        records.append(format_sft_record(
            img_path, "safety_judgment", q_with_choices, chr(65 + correct_idx),
            {**base_meta, "correct_index": correct_idx, "answer_text": correct, "choices": choices}
        ))

    # ── 2. Accident Type Classification (MC 5-choice) — 5대사고유형 (Y/N only) ──
    if major_cat == "5대사고유형" and scenario_id.startswith(("Y-", "N-")):
        q_text = random.choice([
            "What type of accident could occur at this site?",
            "Classify the primary accident risk at this construction site.",
        ])
        choices = ACCIDENT_TYPES_EN[:]
        correct_idx = choices.index(accident_en) if accident_en in choices else None
        if correct_idx is not None:
            random.shuffle(choices)
            correct_idx = choices.index(accident_en)
            q_with_choices = q_text + "\n" + "\n".join(f"{chr(65+i)}) {c}" for i, c in enumerate(choices))
            records.append(format_sft_record(
                img_path, "accident_type_classification", q_with_choices, chr(65 + correct_idx),
                {**base_meta, "correct_index": correct_idx, "answer_text": accident_en, "choices": choices}
            ))

    # ── 3. Hazard Identification (MC 4-choice + bbox) — 5대사고유형 + bbox ──
    if bboxes and major_cat == "5대사고유형":
        q_text = random.choice([
            "Identify the hazard and its location in this image.",
            "Locate and describe the safety hazard in this scene.",
        ])

        # Build correct answer with ALL bboxes in Qwen native format
        bbox_strs = [format_bbox_qwen(bb["label_en"], bb["bbox"]) for bb in bboxes]
        correct = f"Hazard at {' '.join(bbox_strs)}: {desc_en}"

        distractor_ids = select_distractors(scenario_id, n=3)
        distractors = [f"Hazard: {SCENARIO_MAP[d]['desc_en']}" for d in distractor_ids]
        choices = [correct] + distractors
        random.shuffle(choices)
        correct_idx = choices.index(correct)

        q_with_choices = q_text + "\n" + "\n".join(f"{chr(65+i)}) {c}" for i, c in enumerate(choices))
        records.append(format_sft_record(
            img_path, "hazard_identification", q_with_choices, chr(65 + correct_idx),
            {**base_meta, "correct_index": correct_idx, "answer_text": correct, "choices": choices}
        ))

    # ── 4. Causal Reasoning (MC 4-choice) — abnormal only ──
    if major_cat == "5대사고유형" and is_normal is False:
        q_text = random.choice([
            "What is the causal mechanism that makes this situation dangerous?",
            "Why could an accident occur in this scenario?",
            f"Explain why this site has a risk of {accident_en}.",
        ])
        correct = build_causal_text(scenario_id)
        distractor_ids = select_distractors(scenario_id, n=3)
        distractors = [build_causal_text(d) for d in distractor_ids if d in CAUSE_REASON]
        # Fill if not enough
        while len(distractors) < 3:
            extra = distractor_diff_accident(scenario_id, n=1)
            for e in extra:
                if e in CAUSE_REASON and build_causal_text(e) not in distractors:
                    distractors.append(build_causal_text(e))
                    break
            else:
                break

        choices = [correct] + distractors[:3]
        random.shuffle(choices)
        correct_idx = choices.index(correct)

        q_with_choices = q_text + "\n" + "\n".join(f"{chr(65+i)}) {c}" for i, c in enumerate(choices))
        records.append(format_sft_record(
            img_path, "causal_reasoning", q_with_choices, chr(65 + correct_idx),
            {**base_meta, "correct_index": correct_idx, "answer_text": correct, "choices": choices}
        ))

    # ── 5. Object Identification (MC multi-select) ──
    if objects:
        q_text = random.choice([
            "Which of the following objects are present in this image? Select all that apply.",
            "Identify all objects visible in this construction site image.",
        ])
        present = list(dict.fromkeys(o["label_en"] for o in objects))[:4]
        absent_ids = distractor_objects(present_class_ids, n=min(3, max(1, 4 - len(present))))
        absent = [OBJECT_CLASS_MAP[aid][1] for aid in absent_ids]

        all_options = [(name, True) for name in present] + [(name, False) for name in absent]
        random.shuffle(all_options)
        choices = [name for name, _ in all_options]
        correct_letters = [chr(65 + i) for i, (_, is_present) in enumerate(all_options) if is_present]
        answer = ",".join(correct_letters)

        q_with_choices = q_text + "\n" + "\n".join(f"{chr(65+i)}) {c}" for i, c in enumerate(choices))
        records.append(format_sft_record(
            img_path, "object_identification", q_with_choices, answer,
            {**base_meta, "answer_text": ", ".join(present), "choices": choices,
             "correct_indices": [i for i, (_, p) in enumerate(all_options) if p]}
        ))

    # ── 6. Equipment Check (MC 4-choice) — 5대사고유형 + 안전보조장비 ──
    if major_cat in ("5대사고유형", "안전보조장비"):
        q_text = random.choice([
            "What is the status of safety equipment at this site?",
            "Assess the safety equipment and protective measures at this site.",
        ])
        safety_objs = [o["label_en"] for o in objects if o["class_id"].startswith("SO")]
        worker_objs = [o["label_en"] for o in objects if o["class_id"].startswith("WO")]

        if major_cat == "5대사고유형" and is_normal is False:
            correct = f"Safety deficiency: {desc_en}. Immediate corrective action required."
        elif major_cat == "5대사고유형" and is_normal is True:
            correct = f"Safety measures adequate: {desc_en}. Compliance verified."
        else:
            sit_id = folder_info["situation_id"]
            equip = OBJECT_CLASS_MAP.get(sit_id, (sit_id, sit_id))
            equip_en = equip[1] if isinstance(equip, tuple) else equip
            correct = f"Safety accessory '{equip_en}' confirmed present at site."

        distractor_texts = [
            "All safety equipment properly installed, no violations detected.",
            "Multiple safety equipment missing, site shutdown recommended.",
            "Partial compliance — minor deficiencies noted but not critical.",
        ]
        if is_normal is True:
            distractor_texts[0] = "Safety equipment missing, immediate corrective action required."
        random.shuffle(distractor_texts)
        choices = [correct] + distractor_texts[:3]
        random.shuffle(choices)
        correct_idx = choices.index(correct)

        q_with_choices = q_text + "\n" + "\n".join(f"{chr(65+i)}) {c}" for i, c in enumerate(choices))
        records.append(format_sft_record(
            img_path, "equipment_check", q_with_choices, chr(65 + correct_idx),
            {**base_meta, "correct_index": correct_idx, "answer_text": correct, "choices": choices}
        ))

    # ── 7. Situation Description (Open-ended) — all categories ──
    q_text = random.choice([
        "Describe the current situation at this construction site.",
        "Provide a detailed description of this construction work scene.",
    ])
    parts = []
    if major_cat == "5대사고유형":
        status_str = "normal (safe)" if is_normal else "abnormal (hazardous)"
        parts.append(f"This is a {process_en} site. The safety status regarding {accident_en} risk is {status_str}.")
        parts.append(f"Specific condition: {desc_en}.")
    elif major_cat == "주의요망작업":
        parts.append(f"This site involves {desc_en}, which requires special caution.")
    elif major_cat == "안전보조장비":
        sit_id = folder_info["situation_id"]
        equip = OBJECT_CLASS_MAP.get(sit_id, (sit_id, sit_id))
        equip_en = equip[1] if isinstance(equip, tuple) else equip
        parts.append(f"Safety accessory '{equip_en}' is present at this site.")
    if obj_names_en:
        parts.append(f"Detected objects: {obj_str}.")
    weather_map = {"1": "clear", "2": "cloudy", "3": "rainy", "4": "snowy"}
    weather = weather_map.get(str(raw_info.get("Weather_Information", "")), "")
    if weather:
        parts.append(f"Weather: {weather}.")
    worker_alt = raw_info.get("worker_altitude")
    if worker_alt and accident_en in ("fall", "falling object"):
        parts.append(f"Worker altitude: {worker_alt}m.")

    answer_text = " ".join(parts)
    records.append(format_sft_record(
        img_path, "situation_description", q_text, answer_text,
        {**base_meta}
    ))

    # ── 8. Signal Person Prediction (MC 2-choice) — relevant scenarios only ──
    if scenario_id in SIGNAL_PERSON_ALL:
        q_text = random.choice([
            "Is a signal person (flagman) properly deployed at this site?",
            "Does this site have a signal person directing operations?",
        ])
        if scenario_id in SIGNAL_PERSON_PRESENT:
            choices = [
                "Yes — signal person is present and directing operations",
                "No — signal person is absent, creating communication hazard with heavy equipment",
            ]
            correct_idx = 0
        else:
            choices = [
                "Yes — signal person is present and directing operations",
                "No — signal person is absent, creating communication hazard with heavy equipment",
            ]
            correct_idx = 1

        q_with_choices = q_text + "\n" + "\n".join(f"{chr(65+i)}) {c}" for i, c in enumerate(choices))
        records.append(format_sft_record(
            img_path, "signal_person_prediction", q_with_choices, chr(65 + correct_idx),
            {**base_meta, "correct_index": correct_idx, "answer_text": choices[correct_idx], "choices": choices}
        ))

    return records


# ============================================================
# Data processing
# ============================================================

def process_split(split_name: str) -> list[dict]:
    split_dir = os.path.join(DATA_ROOT, split_name)
    source_dir = os.path.join(split_dir, "01.원천데이터")
    label_dir = os.path.join(split_dir, "02.라벨링데이터")

    source_folders = sorted(os.listdir(source_dir))
    records = []
    skipped = 0

    for src_folder in tqdm(source_folders, desc=f"{split_name}"):
        lbl_folder = src_folder.replace("TS_", "TL_").replace("VS_", "VL_")
        lbl_path = os.path.join(label_dir, lbl_folder)
        src_path = os.path.join(source_dir, src_folder)

        if not os.path.isdir(lbl_path):
            skipped += 1
            continue

        folder_info = parse_folder_name(src_folder)

        for img_file in sorted(os.listdir(src_path)):
            if not img_file.endswith(".jpg"):
                continue

            json_path = os.path.join(lbl_path, img_file.replace(".jpg", ".json"))
            img_path_abs = os.path.join(src_path, img_file)

            if not os.path.exists(json_path):
                skipped += 1
                continue

            try:
                with open(json_path, "r", encoding="utf-8") as f:
                    label_data = json.load(f)
            except (json.JSONDecodeError, UnicodeDecodeError):
                skipped += 1
                continue

            raw_info = label_data.get("Raw_Data_Info.", {})
            annotations = label_data.get("Learning_Data_Info.", {}).get("Annotations", [])
            parsed_anns = parse_annotations(annotations)

            situation_id = raw_info.get("Situation_ID", folder_info["situation_id"])
            scenario = SCENARIO_MAP.get(situation_id, {
                "accident": "기타", "accident_en": "other", "process": "기타",
                "process_en": "other", "desc": situation_id, "desc_en": situation_id,
                "is_normal": None,
            })

            vqa_records = generate_vqa(parsed_anns, scenario, situation_id, folder_info, raw_info, img_path_abs)
            records.extend(vqa_records)

    print(f"  {split_name}: {len(records):,} VQA records, {skipped} skipped")
    return records


def main():
    print("=" * 60)
    print("Construction Site Hazard Assessment → HF VQA Dataset (v2)")
    print("=" * 60)

    # Validate distractor coverage before generation
    print("\n[0/3] Validating distractor coverage...")
    validate_distractor_coverage()

    print("\n[1/3] Training...")
    train_records = process_split("Training")

    print("\n[2/3] Validation...")
    val_records = process_split("Validation")

    print("\n[3/3] Saving HuggingFace Dataset...")
    train_ds = Dataset.from_list(train_records)
    val_ds = Dataset.from_list(val_records)
    dataset = DatasetDict({"train": train_ds, "validation": val_ds})
    dataset.save_to_disk(OUTPUT_DIR)

    # Summary
    print(f"\n{'='*60}")
    print(f"Done! Train: {len(train_ds):,} / Validation: {len(val_ds):,}")
    print(f"Saved to: {OUTPUT_DIR}")
    print(f"\nTask types:")
    for t, c in Counter(train_ds["task_type"]).most_common():
        print(f"  {t}: {c:,}")
    print(f"\nAccident types:")
    accident_types = [r["accident_type_en"] for r in train_records if r.get("accident_type_en")]
    for t, c in Counter(accident_types).most_common():
        print(f"  {t}: {c:,}")


if __name__ == "__main__":
    main()
