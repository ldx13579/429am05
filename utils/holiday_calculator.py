import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, Set, Tuple, List
import warnings
warnings.filterwarnings('ignore')


class LunarCalendar:
    """简化农历日历类 - 用于计算春节等农历节日"""
    
    LUNAR_MONTH_DAYS = [
        0x04bd8, 0x04ae0, 0x0a570, 0x054d5, 0x0d260, 0x0d950, 0x16554, 0x056a0, 0x09ad0, 0x055d2,
        0x04ae0, 0x0a5b6, 0x0a4d0, 0x0d250, 0x1d255, 0x0b540, 0x0d6a0, 0x0ada2, 0x095b0, 0x14977,
        0x04970, 0x0a4b0, 0x0b4b5, 0x06a50, 0x06d40, 0x1ab54, 0x02b60, 0x09570, 0x052f2, 0x04970,
        0x06566, 0x0d4a0, 0x0ea50, 0x06e95, 0x05ad0, 0x02b60, 0x186e3, 0x092e0, 0x1c8d7, 0x0c950,
        0x0d4a0, 0x1d8a6, 0x0b550, 0x056a0, 0x1a5b4, 0x025d0, 0x092d0, 0x0d2b2, 0x0a950, 0x0b557,
        0x06ca0, 0x0b550, 0x15355, 0x04da0, 0x0a5b0, 0x14573, 0x052b0, 0x0a9a8, 0x0e950, 0x06aa0,
        0x0aea6, 0x0ab50, 0x04b60, 0x0aae4, 0x0a570, 0x05260, 0x0f263, 0x0d950, 0x05b57, 0x056a0,
        0x096d0, 0x04dd5, 0x04ad0, 0x0a4d0, 0x0d4d4, 0x0d250, 0x0d558, 0x0b540, 0x0b6a0, 0x195a6,
        0x095b0, 0x049b0, 0x0a974, 0x0a4b0, 0x0b27a, 0x06a50, 0x06d40, 0x0af46, 0x0ab60, 0x09570,
        0x04af5, 0x04970, 0x064b0, 0x074a3, 0x0ea50, 0x06b58, 0x055c0, 0x0ab60, 0x096d5, 0x092e0,
        0x0c960, 0x0d954, 0x0d4a0, 0x0da50, 0x07552, 0x056a0, 0x0abb7, 0x025d0, 0x092d0, 0x0cab5,
        0x0a950, 0x0b4a0, 0x0baa4, 0x0ad50, 0x055d9, 0x04ba0, 0x0a5b0, 0x15176, 0x052b0, 0x0a930,
        0x07954, 0x06aa0, 0x0ad50, 0x05b52, 0x04b60, 0x0a6e6, 0x0a4e0, 0x0d260, 0x0ea65, 0x0d530,
        0x05aa0, 0x076a3, 0x096d0, 0x04afb, 0x04ad0, 0x0a4d0, 0x1d0b6, 0x0d250, 0x0d520, 0x0dd45,
        0x0b5a0, 0x056d0, 0x055b2, 0x049b0, 0x0a577, 0x0a4b0, 0x0aa50, 0x1b255, 0x06d20, 0x0ada0
    ]
    
    BASE_YEAR = 1900
    
    @classmethod
    def lunar_to_solar(cls, lunar_year: int, lunar_month: int, lunar_day: int, is_leap: bool = False) -> datetime:
        """
        将农历日期转换为公历日期
        
        Parameters:
        -----------
        lunar_year : 农历年份 (1900-2100)
        lunar_month : 农历月份 (1-12)
        lunar_day : 农历日期 (1-30)
        is_leap : 是否是闰月
        
        Returns:
        --------
        solar_date : 公历日期
        """
        if lunar_year < 1900 or lunar_year > 2100:
            raise ValueError("年份范围应在 1900-2100 之间")
        
        year_idx = lunar_year - cls.BASE_YEAR
        
        if year_idx < 0 or year_idx >= len(cls.LUNAR_MONTH_DAYS):
            raise ValueError(f"不支持的年份: {lunar_year}")
        
        year_info = cls.LUNAR_MONTH_DAYS[year_idx]
        
        leap_month = year_info & 0xf
        
        if is_leap and (leap_month == 0 or leap_month != lunar_month):
            raise ValueError(f"{lunar_year}年没有闰{lunar_month}月")
        
        base_date = datetime(lunar_year, 1, 31)
        
        offset = 0
        
        for m in range(1, lunar_month):
            if m <= leap_month and leap_month > 0:
                offset += cls._get_lunar_month_days(year_info, m, False)
            else:
                offset += cls._get_lunar_month_days(year_info, m, False)
        
        if is_leap:
            offset += cls._get_lunar_month_days(year_info, lunar_month, False)
        
        offset += (lunar_day - 1)
        
        return base_date + timedelta(days=offset)
    
    @classmethod
    def _get_lunar_month_days(cls, year_info: int, month: int, is_leap: bool) -> int:
        """获取农历某月的天数"""
        if month == 0:
            return 0
        
        leap_month = year_info & 0xf
        
        if is_leap and month != leap_month:
            return 0
        
        month_bit = 1 << (16 - month)
        
        if is_leap:
            month_bit = 1 << (16 - leap_month - 1)
        
        if (year_info & month_bit) != 0:
            return 30
        else:
            return 29


class ChineseHolidayCalculator:
    """中国节假日计算器 - 包含调休补班逻辑"""
    
    FIXED_HOLIDAYS = {
        'new_year': [(1, 1)],
        'labor_day': [(5, 1)],
        'national_day': [(10, 1), (10, 2), (10, 3), (10, 4), (10, 5), (10, 6), (10, 7)],
    }
    
    HOLIDAY_DURATION = {
        'spring_festival': 7,
        'qingming': 3,
        'labor_day': 5,
        'dragon_boat': 3,
        'mid_autumn': 3,
        'national_day': 7,
    }
    
    def __init__(self):
        self.lunar_calendar = LunarCalendar()
        self._holiday_cache: Dict[int, Set[datetime.date]] = {}
        self._workday_cache: Dict[int, Set[datetime.date]] = {}
    
    def get_spring_festival(self, year: int) -> datetime.date:
        """
        动态计算春节日期（农历正月初一）
        
        Parameters:
        -----------
        year : 公历年
        
        Returns:
        --------
        spring_festival_date : 春节公历日期
        """
        try:
            return self.lunar_calendar.lunar_to_solar(year, 1, 1).date()
        except Exception as e:
            print(f"警告: 农历计算失败 ({year}), 使用近似值: {e}")
            return self._get_approximate_spring_festival(year)
    
    def _get_approximate_spring_festival(self, year: int) -> datetime.date:
        """获取近似的春节日期（当农历计算失败时）"""
        known_dates = {
            2020: (1, 25), 2021: (2, 12), 2022: (2, 1), 2023: (1, 22),
            2024: (2, 10), 2025: (1, 29), 2026: (2, 17), 2027: (2, 6),
            2028: (1, 26), 2029: (2, 13), 2030: (2, 3)
        }
        
        if year in known_dates:
            month, day = known_dates[year]
            return datetime(year, month, day).date()
        else:
            base_year = 2023
            base_date = datetime(2023, 1, 22).date()
            years_diff = year - base_year
            days_shift = int(years_diff * 354.367 / 365.25 * 12)
            return base_date + timedelta(days=days_shift)
    
    def get_lunar_festival(self, year: int, lunar_month: int, lunar_day: int) -> datetime.date:
        """获取农历节日的公历日期"""
        try:
            return self.lunar_calendar.lunar_to_solar(year, lunar_month, lunar_day).date()
        except:
            return self._get_approximate_lunar_festival(year, lunar_month, lunar_day)
    
    def _get_approximate_lunar_festival(self, year: int, lunar_month: int, lunar_day: int) -> datetime.date:
        """获取近似的农历节日日期"""
        base_offsets = {
            (1, 15): 15,
            (4, 5): 105,
            (5, 5): 125,
            (8, 15): 220,
            (9, 9): 250,
        }
        
        if (lunar_month, lunar_day) in base_offsets:
            base_date = datetime(year, 1, 1).date()
            offset = base_offsets[(lunar_month, lunar_day)]
            return base_date + timedelta(days=offset)
        
        return datetime(year, lunar_month, min(lunar_day, 28)).date()
    
    def generate_holidays_for_year(self, year: int) -> Set[datetime.date]:
        """
        生成某一年的所有节假日（不包含调休）
        
        Parameters:
        -----------
        year : 年份
        
        Returns:
        --------
        holidays : 节假日日期集合
        """
        if year in self._holiday_cache:
            return self._holiday_cache[year]
        
        holidays = set()
        
        for name, dates in self.FIXED_HOLIDAYS.items():
            for month, day in dates:
                holidays.add(datetime(year, month, day).date())
        
        spring_festival = self.get_spring_festival(year)
        for i in range(-1, 7):
            holidays.add(spring_festival + timedelta(days=i))
        
        qingming = self.get_lunar_festival(year, 4, 5)
        for i in range(3):
            holidays.add(qingming + timedelta(days=i))
        
        labor_day = datetime(year, 5, 1).date()
        for i in range(5):
            holidays.add(labor_day + timedelta(days=i))
        
        dragon_boat = self.get_lunar_festival(year, 5, 5)
        for i in range(3):
            holidays.add(dragon_boat + timedelta(days=i))
        
        mid_autumn = self.get_lunar_festival(year, 8, 15)
        for i in range(3):
            holidays.add(mid_autumn + timedelta(days=i))
        
        self._holiday_cache[year] = holidays
        return holidays
    
    def generate_workdays_for_year(self, year: int) -> Set[datetime.date]:
        """
        生成某一年的调休补班日期（周末需要上班的日期）
        
        规则：
        - 春节前后的周末可能需要调休
        - 国庆节前后的周末可能需要调休
        - 其他小长假前后的周末可能需要调休
        
        Parameters:
        -----------
        year : 年份
        
        Returns:
        --------
        workdays : 调休补班日期集合
        """
        if year in self._workday_cache:
            return self._workday_cache[year]
        
        workdays = set()
        
        spring_festival = self.get_spring_festival(year)
        
        week_before = spring_festival - timedelta(days=7)
        for i in range(7):
            check_date = week_before + timedelta(days=i)
            if check_date.weekday() >= 5:
                workdays.add(check_date)
        
        week_after = spring_festival + timedelta(days=7)
        for i in range(7):
            check_date = week_after + timedelta(days=i)
            if check_date.weekday() >= 5:
                workdays.add(check_date)
        
        national_day = datetime(year, 10, 1).date()
        
        week_before_nat = national_day - timedelta(days=7)
        for i in range(7):
            check_date = week_before_nat + timedelta(days=i)
            if check_date.weekday() >= 5:
                workdays.add(check_date)
        
        week_after_nat = national_day + timedelta(days=7)
        for i in range(7):
            check_date = week_after_nat + timedelta(days=i)
            if check_date.weekday() >= 5:
                workdays.add(check_date)
        
        labor_day = datetime(year, 5, 1).date()
        for i in range(-7, 12):
            check_date = labor_day + timedelta(days=i)
            if check_date.weekday() >= 5:
                workdays.add(check_date)
        
        qingming = self.get_lunar_festival(year, 4, 5)
        for i in range(-7, 10):
            check_date = qingming + timedelta(days=i)
            if check_date.weekday() >= 5:
                workdays.add(check_date)
        
        self._workday_cache[year] = workdays
        return workdays
    
    def is_holiday(self, date: datetime.date) -> bool:
        """检查日期是否是节假日"""
        holidays = self.generate_holidays_for_year(date.year)
        return date in holidays
    
    def is_workday_adjustment(self, date: datetime.date) -> bool:
        """检查日期是否是调休补班日（周末但需要上班）"""
        workdays = self.generate_workdays_for_year(date.year)
        return date in workdays
    
    def is_actual_workday(self, date: datetime.date) -> bool:
        """
        检查日期是否是实际工作日
        
        规则：
        - 周一到周五，且不是节假日 → 工作日
        - 周六周日，但属于调休补班 → 工作日
        - 其他情况 → 非工作日
        """
        if self.is_workday_adjustment(date):
            return True
        
        if self.is_holiday(date):
            return False
        
        return date.weekday() < 5
    
    def get_working_day_marker(self, date: datetime.date) -> Dict[str, int]:
        """
        获取工作日标记
        
        Parameters:
        -----------
        date : 日期
        
        Returns:
        --------
        markers : 包含各种标记的字典
        """
        is_holiday = self.is_holiday(date)
        is_work_adjustment = self.is_workday_adjustment(date)
        is_weekend = date.weekday() >= 5
        is_actual_workday = self.is_actual_workday(date)
        
        return {
            'is_holiday': 1 if is_holiday else 0,
            'is_weekend': 1 if is_weekend else 0,
            'is_work_adjustment': 1 if is_work_adjustment else 0,
            'is_actual_workday': 1 if is_actual_workday else 0,
            'is_actual_weekend_or_holiday': 0 if is_actual_workday else 1
        }
    
    def get_holiday_type(self, date: datetime.date) -> str:
        """获取节假日类型"""
        if not self.is_holiday(date):
            return 'normal'
        
        year = date.year
        
        spring_festival = self.get_spring_festival(year)
        for i in range(-1, 7):
            if date == spring_festival + timedelta(days=i):
                return 'spring_festival'
        
        for month, day in [(1, 1), (1, 2), (1, 3)]:
            if date == datetime(year, month, day).date():
                return 'new_year'
        
        labor_day = datetime(year, 5, 1).date()
        for i in range(5):
            if date == labor_day + timedelta(days=i):
                return 'labor_day'
        
        for i in range(7):
            if date == datetime(year, 10, i+1).date():
                return 'national_day'
        
        qingming = self.get_lunar_festival(year, 4, 5)
        for i in range(3):
            if date == qingming + timedelta(days=i):
                return 'qingming'
        
        dragon_boat = self.get_lunar_festival(year, 5, 5)
        for i in range(3):
            if date == dragon_boat + timedelta(days=i):
                return 'dragon_boat'
        
        mid_autumn = self.get_lunar_festival(year, 8, 15)
        for i in range(3):
            if date == mid_autumn + timedelta(days=i):
                return 'mid_autumn'
        
        return 'other_holiday'


def calculate_working_day_features(time_index: pd.DatetimeIndex) -> pd.DataFrame:
    """
    计算工作日特征（包含调休补班逻辑）
    
    Parameters:
    -----------
    time_index : 时间索引
    
    Returns:
    --------
    features_df : 工作日特征DataFrame
    """
    calculator = ChineseHolidayCalculator()
    
    features = []
    
    for timestamp in time_index:
        date = timestamp.date()
        markers = calculator.get_working_day_marker(date)
        markers['holiday_type'] = calculator.get_holiday_type(date)
        markers['date'] = date
        features.append(markers)
    
    df = pd.DataFrame(features)
    df.index = time_index
    
    holiday_type_dummies = pd.get_dummies(df['holiday_type'], prefix='holiday_type')
    df = pd.concat([df, holiday_type_dummies], axis=1)
    df = df.drop(columns=['holiday_type', 'date'])
    
    return df


if __name__ == "__main__":
    print("=" * 60)
    print("中国节假日计算器测试")
    print("=" * 60)
    
    calculator = ChineseHolidayCalculator()
    
    print("\n1. 测试农历日期转换:")
    for year in [2020, 2021, 2022, 2023, 2024, 2025, 2026]:
        spring_festival = calculator.get_spring_festival(year)
        print(f"   {year}年春节: {spring_festival}")
    
    print("\n2. 测试调休补班逻辑:")
    
    test_dates = [
        datetime(2023, 1, 21).date(),
        datetime(2023, 1, 22).date(),
        datetime(2023, 1, 28).date(),
        datetime(2023, 1, 29).date(),
        datetime(2023, 10, 1).date(),
        datetime(2023, 10, 7).date(),
        datetime(2023, 10, 8).date(),
        datetime(2023, 5, 1).date(),
    ]
    
    for date in test_dates:
        markers = calculator.get_working_day_marker(date)
        holiday_type = calculator.get_holiday_type(date)
        print(f"\n   日期: {date} (星期{['一','二','三','四','五','六','日'][date.weekday()]})")
        print(f"   - 节假日类型: {holiday_type}")
        print(f"   - 是节假日: {markers['is_holiday'] == 1}")
        print(f"   - 是周末: {markers['is_weekend'] == 1}")
        print(f"   - 调休补班: {markers['is_work_adjustment'] == 1}")
        print(f"   - 实际工作日: {markers['is_actual_workday'] == 1}")
    
    print("\n3. 测试春节附近日期:")
    year = 2023
    spring_festival = calculator.get_spring_festival(year)
    print(f"   {year}年春节: {spring_festival}")
    
    for i in range(-7, 14):
        date = spring_festival + timedelta(days=i)
        markers = calculator.get_working_day_marker(date)
        status = "工作日" if markers['is_actual_workday'] == 1 else "休息日"
        adjustment = " (调休补班)" if markers['is_work_adjustment'] == 1 else ""
        holiday = " (节假日)" if markers['is_holiday'] == 1 else ""
        print(f"   {date} (星期{['一','二','三','四','五','六','日'][date.weekday()]}): {status}{adjustment}{holiday}")
    
    print("\n" + "=" * 60)
    print("测试完成!")
    print("=" * 60)
