import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent))
from config.settings import DATA_GENERATION, DATA_DIR, FEATURES


class ElectricityLoadDataGenerator:
    """电力负荷数据生成器 - 生成模拟的区域级用电量数据及相关特征"""
    
    def __init__(self, start_date: str, end_date: str, freq: str = "H", random_seed: int = 42):
        self.start_date = pd.to_datetime(start_date)
        self.end_date = pd.to_datetime(end_date)
        self.freq = freq
        self.random_seed = random_seed
        np.random.seed(random_seed)
        
    def generate_time_index(self) -> pd.DatetimeIndex:
        """生成时间索引"""
        return pd.date_range(start=self.start_date, end=self.end_date, freq=self.freq)
    
    def generate_meteorological_features(self, time_index: pd.DatetimeIndex) -> pd.DataFrame:
        """生成气象特征：温度、湿度、风速、日照"""
        n = len(time_index)
        
        hour = time_index.hour
        month = time_index.month
        
        temperature = self._generate_temperature(hour, month, n)
        humidity = self._generate_humidity(temperature, hour, n)
        wind_speed = self._generate_wind_speed(month, n)
        solar_radiation = self._generate_solar_radiation(hour, month, temperature, n)
        
        return pd.DataFrame({
            'temperature': temperature,
            'humidity': humidity,
            'wind_speed': wind_speed,
            'solar_radiation': solar_radiation
        }, index=time_index)
    
    def _generate_temperature(self, hour: np.ndarray, month: np.ndarray, n: int) -> np.ndarray:
        """生成温度数据，考虑日变化和季节变化"""
        seasonal_amplitude = 15 * np.sin(2 * np.pi * (month - 7) / 12)
        daily_amplitude = 8 * np.sin(2 * np.pi * (hour - 14) / 24)
        base_temp = 15 + seasonal_amplitude + daily_amplitude
        noise = np.random.normal(0, 2, n)
        return np.clip(base_temp + noise, -15, 45)
    
    def _generate_humidity(self, temperature: np.ndarray, hour: np.ndarray, n: int) -> np.ndarray:
        """生成湿度数据，与温度负相关"""
        base_humidity = 60 - 0.8 * temperature + 10 * np.sin(2 * np.pi * (hour - 6) / 24)
        noise = np.random.normal(0, 5, n)
        return np.clip(base_humidity + noise, 20, 100)
    
    def _generate_wind_speed(self, month: np.ndarray, n: int) -> np.ndarray:
        """生成风速数据，考虑季节性变化"""
        base_wind = 3 + 2 * np.sin(2 * np.pi * (month - 3) / 12)
        noise = np.random.gamma(2, 1, n)
        return np.clip(base_wind + noise, 0, 25)
    
    def _generate_solar_radiation(self, hour: np.ndarray, month: np.ndarray, 
                                    temperature: np.ndarray, n: int) -> np.ndarray:
        """生成日照辐射数据"""
        daily_pattern = np.maximum(0, np.sin(2 * np.pi * (hour - 6) / 12))
        seasonal_pattern = 0.5 + 0.5 * np.sin(2 * np.pi * (month - 6) / 12)
        cloud_cover = np.random.uniform(0, 0.4, n)
        
        base_radiation = 800 * daily_pattern * seasonal_pattern * (1 - cloud_cover)
        noise = np.random.normal(0, 50, n)
        return np.clip(base_radiation + noise, 0, 1200)
    
    def generate_calendar_features(self, time_index: pd.DatetimeIndex) -> pd.DataFrame:
        """生成日历特征：小时、星期几、月份、是否周末"""
        return pd.DataFrame({
            'hour': time_index.hour,
            'day_of_week': time_index.dayofweek,
            'month': time_index.month,
            'is_weekend': (time_index.dayofweek >= 5).astype(int)
        }, index=time_index)
    
    def generate_holiday_features(self, time_index: pd.DatetimeIndex) -> pd.DataFrame:
        """生成节假日特征"""
        holidays = self._get_chinese_holidays(time_index.year.unique())
        is_holiday = np.array([1 if date.date() in holidays else 0 for date in time_index])
        
        return pd.DataFrame({
            'is_holiday': is_holiday
        }, index=time_index)
    
    def _get_chinese_holidays(self, years: list) -> set:
        """生成中国节假日日期"""
        holidays = set()
        for year in years:
            holidays.add(datetime(year, 1, 1).date())
            holidays.add(datetime(year, 1, 2).date())
            holidays.add(datetime(year, 1, 3).date())
            
            holidays.add(datetime(year, 10, 1).date())
            holidays.add(datetime(year, 10, 2).date())
            holidays.add(datetime(year, 10, 3).date())
            holidays.add(datetime(year, 10, 4).date())
            holidays.add(datetime(year, 10, 5).date())
            holidays.add(datetime(year, 10, 6).date())
            holidays.add(datetime(year, 10, 7).date())
            
            spring_festival_day = self._calculate_spring_festival(year)
            for i in range(-1, 7):
                holidays.add(spring_festival_day + timedelta(days=i))
            
            may_day = datetime(year, 5, 1).date()
            for i in range(5):
                holidays.add(may_day + timedelta(days=i))
        
        return holidays
    
    def _calculate_spring_festival(self, year: int) -> datetime.date:
        """简化计算春节日期"""
        if year == 2020:
            return datetime(2020, 1, 25).date()
        elif year == 2021:
            return datetime(2021, 2, 12).date()
        elif year == 2022:
            return datetime(2022, 2, 1).date()
        elif year == 2023:
            return datetime(2023, 1, 22).date()
        else:
            return datetime(year, 2, 1).date()
    
    def generate_electricity_load(self, time_index: pd.DatetimeIndex, 
                                    meteorological: pd.DataFrame,
                                    calendar: pd.DataFrame,
                                    holidays: pd.DataFrame) -> pd.Series:
        """生成电力负荷数据，基于真实物理规律和模拟特征"""
        n = len(time_index)
        
        hour = calendar['hour'].values
        day_of_week = calendar['day_of_week'].values
        month = calendar['month'].values
        is_weekend = calendar['is_weekend'].values
        is_holiday = holidays['is_holiday'].values
        
        temperature = meteorological['temperature'].values
        humidity = meteorological['humidity'].values
        solar_radiation = meteorological['solar_radiation'].values
        wind_speed = meteorological['wind_speed'].values
        
        base_load = 500
        
        daily_pattern = self._hourly_pattern(hour)
        
        weekly_pattern = np.where(is_weekend, 0.85, 1.0)
        weekly_pattern = np.where(day_of_week == 0, 0.92, weekly_pattern)
        weekly_pattern = np.where(day_of_week == 4, 1.05, weekly_pattern)
        
        holiday_effect = np.where(is_holiday, 0.75, 1.0)
        
        seasonal_pattern = 1.0 + 0.2 * np.sin(2 * np.pi * (month - 7) / 12)
        
        cooling_effect = self._cooling_heating_effect(temperature)
        
        humidity_effect = 1.0 + 0.002 * humidity
        
        solar_effect = 1.0 + 0.0003 * solar_radiation
        
        wind_effect = 1.0 - 0.005 * wind_speed
        
        trend = 1.0 + 0.00005 * np.arange(n)
        
        noise = np.random.normal(0, 0.03, n)
        
        load = (base_load * daily_pattern * weekly_pattern * holiday_effect * 
                seasonal_pattern * cooling_effect * humidity_effect * 
                solar_effect * wind_effect * trend * (1 + noise))
        
        return pd.Series(load, index=time_index, name='electricity_load')
    
    def _hourly_pattern(self, hour: np.ndarray) -> np.ndarray:
        """生成日负荷模式"""
        pattern = np.zeros_like(hour, dtype=float)
        
        for h in range(24):
            if h < 6:
                pattern[hour == h] = 0.5 + 0.05 * np.sin(2 * np.pi * h / 24)
            elif h < 9:
                pattern[hour == h] = 0.8 + 0.2 * (h - 6) / 3
            elif h < 12:
                pattern[hour == h] = 1.0 + 0.1 * np.sin(2 * np.pi * (h - 9) / 6)
            elif h < 14:
                pattern[hour == h] = 1.05 - 0.05 * (h - 12) / 2
            elif h < 18:
                pattern[hour == h] = 1.0 + 0.15 * np.sin(2 * np.pi * (h - 14) / 8)
            elif h < 22:
                pattern[hour == h] = 1.1 - 0.2 * (h - 18) / 4
            else:
                pattern[hour == h] = 0.9 - 0.3 * (h - 22) / 2
        
        return pattern
    
    def _cooling_heating_effect(self, temperature: np.ndarray) -> np.ndarray:
        """生成制冷制热效应"""
        cooling_effect = np.where(temperature > 26, 1.0 + 0.015 * (temperature - 26), 1.0)
        heating_effect = np.where(temperature < 18, 1.0 + 0.01 * (18 - temperature), 1.0)
        return cooling_effect * heating_effect
    
    def generate_lag_features(self, load: pd.Series) -> pd.DataFrame:
        """生成滞后特征"""
        return pd.DataFrame({
            'load_lag_1h': load.shift(1),
            'load_lag_24h': load.shift(24),
            'load_lag_7d': load.shift(7 * 24)
        }, index=load.index)
    
    def generate_all_data(self) -> pd.DataFrame:
        """生成完整数据集"""
        print("生成时间索引...")
        time_index = self.generate_time_index()
        
        print("生成气象特征...")
        meteorological = self.generate_meteorological_features(time_index)
        
        print("生成日历特征...")
        calendar = self.generate_calendar_features(time_index)
        
        print("生成节假日特征...")
        holidays = self.generate_holiday_features(time_index)
        
        print("生成电力负荷数据...")
        load = self.generate_electricity_load(time_index, meteorological, calendar, holidays)
        
        print("生成滞后特征...")
        lag_features = self.generate_lag_features(load)
        
        print("合并所有特征...")
        df = pd.concat([
            load.to_frame('electricity_load'),
            meteorological,
            calendar,
            holidays,
            lag_features
        ], axis=1)
        
        df = df.dropna()
        
        return df


def main():
    """主函数：生成并保存数据"""
    print("=" * 50)
    print("开始生成电力负荷预测数据")
    print("=" * 50)
    
    generator = ElectricityLoadDataGenerator(
        start_date=DATA_GENERATION['start_date'],
        end_date=DATA_GENERATION['end_date'],
        freq=DATA_GENERATION['freq'],
        random_seed=DATA_GENERATION['random_seed']
    )
    
    df = generator.generate_all_data()
    
    output_path = DATA_DIR / 'electricity_load_data.csv'
    df.to_csv(output_path)
    
    print(f"\n数据保存到: {output_path}")
    print(f"数据形状: {df.shape}")
    print(f"时间范围: {df.index[0]} 到 {df.index[-1]}")
    print("\n数据列:")
    print(df.columns.tolist())
    print("\n数据描述:")
    print(df.describe())
    
    print("\n" + "=" * 50)
    print("数据生成完成!")
    print("=" * 50)
    
    return df


if __name__ == "__main__":
    main()
