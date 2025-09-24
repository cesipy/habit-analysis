import pandas as pd
import matplotlib.pyplot as plt
import calmap
import io
import numpy as np
import seaborn as sns

def analyze_habit_data(csv_filepath):
    try:
        df = pd.read_csv(csv_filepath)
        df["entry_date"] = pd.to_datetime(df["entry_date"], format="%Y%m%d")

        unique_tasks = df["task_id"].unique()

        for task_id in unique_tasks:
            task_df = df[df["task_id"] == task_id].copy()
            habit_title = task_df["title"].iloc[0]

            if task_df.empty:
                continue

            status_counts = task_df["entry_type"].value_counts()
            completed_count = status_counts.get("completed_manually", 0)
            missed_count = status_counts.get("missed_manually", 0) + status_counts.get("missed_auto", 0)
            total_logged = completed_count + missed_count

            if total_logged > 0:
                success_rate = (completed_count / total_logged) * 100
                print(f"{habit_title}: {success_rate:.1f}% ({completed_count}/{total_logged})")
            else:
                continue

            task_df_sorted = task_df.sort_values("entry_date")
            completed_dates = task_df_sorted[task_df_sorted["entry_type"] == "completed_manually"]["entry_date"]

            if len(completed_dates) > 0:
                date_diffs = completed_dates.diff().dt.days
                streak_breaks = (date_diffs > 1) | (date_diffs.isna())
                streak_groups = streak_breaks.cumsum()

                streak_lengths = completed_dates.groupby(streak_groups).count()
                longest_streak = streak_lengths.max() if len(streak_lengths) > 0 else 0
                current_streak = streak_lengths.iloc[-1] if len(streak_lengths) > 0 else 0
                avg_streak = streak_lengths.mean() if len(streak_lengths) > 0 else 0

                task_df_sorted["day_of_week"] = task_df_sorted["entry_date"].dt.day_name()
                completed_by_day = task_df_sorted[task_df_sorted["entry_type"] == "completed_manually"]["day_of_week"].value_counts()
                missed_by_day = task_df_sorted[task_df_sorted["entry_type"].isin(["missed_manually", "missed_auto"])]["day_of_week"].value_counts()

                if len(completed_dates) > 1:
                    task_df_sorted["year_month"] = task_df_sorted["entry_date"].dt.to_period("M")
                    monthly_completed = task_df_sorted[task_df_sorted["entry_type"] == "completed_manually"].groupby("year_month").size()
                    monthly_total = task_df_sorted[task_df_sorted["entry_type"].isin(["completed_manually", "missed_manually", "missed_auto"])].groupby("year_month").size()
                    monthly_success_rate = (monthly_completed / monthly_total * 100).fillna(0)

                plt.figure(figsize=(10, 6))
                days_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
                day_success_rates = []
                for day in days_order:
                    comp = completed_by_day.get(day, 0)
                    miss = missed_by_day.get(day, 0)
                    total = comp + miss
                    rate = (comp / total * 100) if total > 0 else 0
                    day_success_rates.append(rate)

                plt.bar(days_order, day_success_rates, color=["#2ecc71" if rate >= 50 else "#e74c3c" for rate in day_success_rates])
                plt.title(f"{habit_title} - by day")
                plt.ylabel("Success Rate (%)")
                plt.xticks(rotation=45)
                plt.ylim(0, 100)
                for i, rate in enumerate(day_success_rates):
                    plt.text(i, rate + 2, f"{rate:.0f}%", ha="center")
                plt.tight_layout()
                plt.show()

                if len(monthly_success_rate) > 1:
                    plt.figure(figsize=(12, 6))
                    months = [str(m) for m in monthly_success_rate.index]
                    rates = monthly_success_rate.values
                    plt.plot(months, rates, marker="o", linewidth=2, markersize=8, color="#3498db")
                    plt.fill_between(months, rates, alpha=0.3, color="#3498db")
                    plt.title(f"{habit_title} - monthly trend")
                    plt.ylabel("Success Rate (%)")
                    plt.xlabel("Month")
                    plt.xticks(rotation=45)
                    plt.ylim(0, 100)
                    plt.grid(True, alpha=0.3)
                    for i, rate in enumerate(rates):
                        plt.text(i, rate + 2, f"{rate:.0f}%", ha="center")
                    plt.tight_layout()
                    plt.show()

                if len(streak_lengths) > 1:
                    plt.figure(figsize=(10, 6))
                    plt.hist(streak_lengths.values, bins=min(15, len(streak_lengths)),
                            color="#9b59b6", alpha=0.7, edgecolor="black")
                    plt.axvline(avg_streak, color="red", linestyle="--",
                               label=f"avg: {avg_streak:.1f}")
                    plt.axvline(longest_streak, color="green", linestyle="--",
                               label=f"max: {longest_streak}")
                    plt.title(f"{habit_title} - streak distribution")
                    plt.xlabel("days")
                    plt.ylabel("count")
                    plt.legend()
                    plt.grid(True, alpha=0.3)
                    plt.tight_layout()
                    plt.show()

                task_df_daily = task_df_sorted[task_df_sorted["entry_type"].isin(["completed_manually", "missed_manually", "missed_auto"])].copy()
                if len(task_df_daily) > 7:
                    task_df_daily["success"] = (task_df_daily["entry_type"] == "completed_manually").astype(int)
                    task_df_daily = task_df_daily.set_index("entry_date").sort_index()
                    rolling_success = task_df_daily["success"].rolling(window=7, min_periods=1).mean() * 100

                    plt.figure(figsize=(14, 6))
                    plt.plot(rolling_success.index, rolling_success.values,
                            linewidth=2, color="#f39c12", alpha=0.8)
                    plt.fill_between(rolling_success.index, rolling_success.values,
                                   alpha=0.3, color="#f39c12")
                    plt.axhline(y=success_rate, color="red", linestyle=":",
                               label=f"overall avg: {success_rate:.1f}%")
                    plt.title(f"{habit_title} - 7day rolling")
                    plt.ylabel("Success Rate (%)")
                    plt.ylim(0, 100)
                    plt.legend()
                    plt.grid(True, alpha=0.3)
                    plt.xticks(rotation=45)
                    plt.tight_layout()
                    plt.show()

            def map_status_to_value(status):
                if status == "completed_manually":
                    return 1
                elif status in ["missed_manually", "missed_auto"]:
                    return -1
                return 0

            task_df["plot_value"] = task_df["entry_type"].apply(map_status_to_value)
            events = task_df.set_index("entry_date")["plot_value"]
            events = events[events != 0]

            if events.empty:
                continue

            plt.figure(figsize=(12, 6))
            ax = calmap.yearplot(
                events, year=events.index.year.max(), vmin=-1, vmax=1, cmap="PiYG", fillcolor="grey")
            fig = ax.figure

            fig.suptitle(f"{habit_title}", fontsize=16)
            plt.tight_layout(rect=[0, 0, 1, 0.95])
            plt.show()

    except FileNotFoundError:
        print(f"file not found: {csv_filepath}")
    except Exception as e:
        print(f"error: {e}")


if __name__ == "__main__":
    csv_file = "res/habit-tracks.csv"
    analyze_habit_data(csv_file)