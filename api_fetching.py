import requests
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from collections import Counter
import matplotlib.patches as mpatches
from wordcloud import WordCloud
from PIL import Image
import io

# Set style
plt.style.use('dark_background')
sns.set_palette("husl")


class NASAAPODAnalyzer:
    def __init__(self, api_key):
        self.api_key = api_key
        self.base_url = "https://api.nasa.gov/planetary/apod"
        self.data = []

    def fetch_data(self, days=365):
        """Fetch APOD data for the specified number of days"""
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days)

        current_date = start_date
        while current_date <= end_date:
            try:
                params = {
                    'api_key': self.api_key,
                    'date': current_date.strftime('%Y-%m-%d')
                }

                response = requests.get(self.base_url, params=params)
                response.raise_for_status()

                data = response.json()
                if 'msg' not in data:  # Skip error responses
                    self.data.append(data)

            except requests.exceptions.RequestException as e:
                print(f"Error fetching data for {current_date}: {e}")

            current_date += timedelta(days=1)

            # Add delay to respect rate limits
            import time
            time.sleep(0.1)

        print(f"Successfully fetched {len(self.data)} APOD entries")

    def create_visualizations(self):
        """Create multiple visualizations from the APOD data"""
        if not self.data:
            print("No data available. Please fetch data first.")
            return

        df = self._prepare_dataframe()

        # Create a figure with multiple subplots
        fig = plt.figure(figsize=(20, 16))

        # 1. Media type distribution (pie chart)
        ax1 = plt.subplot2grid((3, 3), (0, 0))
        self._plot_media_type_distribution(df, ax1)

        # 2. Monthly distribution (heatmap)
        ax2 = plt.subplot2grid((3, 3), (0, 1), colspan=2)
        self._plot_monthly_heatmap(df, ax2)

        # 3. Copyright distribution
        ax3 = plt.subplot2grid((3, 3), (1, 0))
        self._plot_copyright_distribution(df, ax3)

        # 4. Title word cloud
        ax4 = plt.subplot2grid((3, 3), (1, 1), colspan=2)
        self._plot_title_wordcloud(df, ax4)

        # 5. HD availability over time
        ax5 = plt.subplot2grid((3, 3), (2, 0), colspan=3)
        self._plot_hd_availability_timeline(df, ax5)

        plt.tight_layout()
        plt.suptitle('NASA Astronomy Picture of the Day Analysis\nSpace Imagery Insights',
                     fontsize=16, fontweight='bold', y=1.02)
        plt.show()

        # Additional specialized plots
        self._create_additional_plots(df)

    def _prepare_dataframe(self):
        """Prepare DataFrame from the fetched data"""
        df = pd.DataFrame(self.data)
        df['date'] = pd.to_datetime(df['date'])
        df['year'] = df['date'].dt.year
        df['month'] = df['date'].dt.month
        df['day_of_week'] = df['date'].dt.day_name()
        df['has_hdurl'] = df['hdurl'].notna()
        df['copyright'] = df['copyright'].fillna('Unknown')

        # Extract image type from URL
        df['media_type'] = df['media_type']

        return df

    def _plot_media_type_distribution(self, df, ax):
        """Plot distribution of media types"""
        media_counts = df['media_type'].value_counts()

        colors = ['#ff6b6b', '#4ecdc4', '#45b7d1', '#f9ca24']
        wedges, texts, autotexts = ax.pie(media_counts.values, labels=media_counts.index,
                                          autopct='%1.1f%%', colors=colors, startangle=90)

        for autotext in autotexts:
            autotext.set_color('white')
            autotext.set_fontweight('bold')

        ax.set_title('Distribution of Media Types', fontweight='bold', pad=20)
        ax.axis('equal')

    def _plot_monthly_heatmap(self, df, ax):
        """Create heatmap of APOD posts by month and year"""
        heatmap_data = df.pivot_table(index='year', columns='month',
                                      aggfunc='size', fill_value=0)

        sns.heatmap(heatmap_data, annot=True, fmt='d', cmap='magma',
                    cbar_kws={'label': 'Number of Posts'}, ax=ax)

        ax.set_title('APOD Posts Heatmap (Year vs Month)', fontweight='bold', pad=20)
        ax.set_xlabel('Month')
        ax.set_ylabel('Year')

    def _plot_copyright_distribution(self, df, ax):
        """Plot distribution of top copyright holders"""
        top_copyrights = df['copyright'].value_counts().head(8)

        colors = plt.cm.Set3(np.linspace(0, 1, len(top_copyrights)))
        bars = ax.barh(range(len(top_copyrights)), top_copyrights.values, color=colors)

        ax.set_yticks(range(len(top_copyrights)))
        ax.set_yticklabels([self._truncate_text(str(x), 20) for x in top_copyrights.index])
        ax.invert_yaxis()

        ax.set_title('Top Copyright Holders', fontweight='bold', pad=20)
        ax.set_xlabel('Number of Images')

        # Add value labels on bars
        for i, v in enumerate(top_copyrights.values):
            ax.text(v + 0.1, i, str(v), va='center', fontweight='bold')

    def _plot_title_wordcloud(self, df, ax):
        """Create word cloud from APOD titles"""
        text = ' '.join(df['title'].dropna().astype(str))

        # Create a mask in the shape of a rocket
        x, y = np.ogrid[:300, :300]
        mask = (x - 150) ** 2 + (y - 150) ** 2 > 130 ** 2
        mask = 255 * mask.astype(int)

        wordcloud = WordCloud(width=800, height=400, background_color='black',
                              colormap='plasma', mask=mask, contour_width=1,
                              contour_color='steelblue').generate(text)

        ax.imshow(wordcloud, interpolation='bilinear')
        ax.set_title('Word Cloud of APOD Titles', fontweight='bold', pad=20)
        ax.axis('off')

    def _plot_hd_availability_timeline(self, df, ax):
        """Plot HD availability timeline"""
        hd_timeline = df.groupby('date')['has_hdurl'].mean().rolling(window=30).mean()

        ax.plot(hd_timeline.index, hd_timeline.values * 100,
                linewidth=2, color='#00ff9f', alpha=0.8)

        ax.fill_between(hd_timeline.index, hd_timeline.values * 100, alpha=0.3, color='#00ff9f')

        ax.set_title('HD Image Availability Timeline (30-day moving average)',
                     fontweight='bold', pad=20)
        ax.set_ylabel('Percentage with HD Available (%)')
        ax.set_xlabel('Date')
        ax.grid(True, alpha=0.3)

        # Add trend line
        z = np.polyfit(range(len(hd_timeline)), hd_timeline.values * 100, 1)
        p = np.poly1d(z)
        ax.plot(hd_timeline.index, p(range(len(hd_timeline))), 'r--', alpha=0.7,
                label=f'Trend: {"+" if z[0] > 0 else ""}{z[0]:.3f}%/day')
        ax.legend()

    def _create_additional_plots(self, df):
        """Create additional specialized plots"""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Additional APOD Insights', fontsize=16, fontweight='bold')

        # 1. Day of week distribution
        day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        day_counts = df['day_of_week'].value_counts().reindex(day_order)
        ax1.bar(range(len(day_counts)), day_counts.values, color=plt.cm.viridis(np.linspace(0, 1, 7)))
        ax1.set_title('Posts by Day of Week', fontweight='bold')
        ax1.set_xticks(range(len(day_counts)))
        ax1.set_xticklabels([day[:3] for day in day_counts.index])
        ax1.set_ylabel('Number of Posts')

        # 2. Media type evolution
        media_evolution = df.pivot_table(index='year', columns='media_type', aggfunc='size', fill_value=0)
        media_evolution.plot(kind='area', stacked=True, ax=ax2, colormap='Set2', alpha=0.8)
        ax2.set_title('Media Type Evolution Over Years', fontweight='bold')
        ax2.set_ylabel('Number of Posts')
        ax2.legend(title='Media Type')

        # 3. Title length analysis
        df['title_length'] = df['title'].str.len()
        sns.boxplot(data=df, x='media_type', y='title_length', ax=ax3)
        ax3.set_title('Title Length by Media Type', fontweight='bold')
        ax3.set_ylabel('Title Length (characters)')
        ax3.set_xlabel('Media Type')

        # 4. HD availability by media type
        hd_by_media = df.groupby('media_type')['has_hdurl'].mean() * 100
        ax4.bar(range(len(hd_by_media)), hd_by_media.values,
                color=plt.cm.coolwarm(np.linspace(0, 1, len(hd_by_media))))
        ax4.set_title('HD Availability by Media Type', fontweight='bold')
        ax4.set_ylabel('Percentage with HD Available (%)')
        ax4.set_xticks(range(len(hd_by_media)))
        ax4.set_xticklabels(hd_by_media.index)

        plt.tight_layout()
        plt.show()

    def _truncate_text(self, text, max_length):
        """Truncate text with ellipsis if too long"""
        return text if len(text) <= max_length else text[:max_length - 3] + '...'


# Usage example
def main():
    
    API_KEY = "zEdf7qINQf4Sh7drFgD6AsTAbSlp0gfhCdsfAfVF"  

    # Create analyzer instance
    analyzer = NASAAPODAnalyzer(API_KEY)

    # Fetch data (10 days)
    print("Fetching NASA APOD data...")
    analyzer.fetch_data(days=10)

    # Create visualizations
    print("Creating visualizations...")
    analyzer.create_visualizations()


if __name__ == "__main__":
    main()