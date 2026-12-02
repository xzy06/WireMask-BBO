"""Render the updated adaptec1 comparison from saved evaluation logs."""
from pathlib import Path
import csv
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter, MultipleLocator

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
COMBINED = RUNS/"adaptec1_coordinate_suffix_continuation_20261109"
SUFFIX = RUNS/"adaptec1_anchor_suffix_seed2026_12000_20261109"
ORDER_PREVIOUS = RUNS/"adaptec1_mutation_seed2026_6000_20261109"


def load(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    coordinate = load(COMBINED/"coordinate_swap_2026_combined_curve.csv")[99:]
    order = load(OUT/"order_swap_2026_curve.csv")
    suffix = load(SUFFIX/"anchor_suffix_2026_curve.csv")
    previous = load(ORDER_PREVIOUS/"order_swap_2026_curve.csv")
    summary = json.loads((OUT/"order_swap_2026_summary.json").read_text(encoding="utf-8"))
    layout = load(OUT/"order_swap_2026_layout.csv")
    assert len(layout) == len({v["macro"] for v in layout}) == 543
    assert len(coordinate) == 12001 and len(order) == 9000 and len(suffix) == 12000
    assert len(previous) == 6000 and previous == order[:6000]
    assert [int(r["mutation_evaluation"]) for r in coordinate] == list(range(12001))
    for records in (order, suffix):
        assert [int(r["attempt"]) for r in records] == list(range(1,len(records)+1))
    series = [
        ("坐标交换",[int(float(v["best_mhpwl"])) for v in coordinate],"#245da6"),
        ("顺序交换",[639100]+[int(float(v["best_mhpwl"])) for v in order],"#bc6419"),
        ("锚点 + 后缀重放",[639100]+[int(float(v["best_mhpwl"])) for v in suffix],"#168069"),
    ]
    assert series[1][1][-1] == summary["final_mhpwl"]
    assert all(all(a >= b for a,b in zip(y,y[1:])) for _,y,_ in series)
    font = Path("C:/Windows/Fonts/msyh.ttc")
    font_manager.fontManager.addfont(font)
    plt.rcParams.update({"font.family":font_manager.FontProperties(fname=font).get_name(),
                         "axes.unicode_minus":False,"font.size":11})
    fig, axes = plt.subplots(1,2,figsize=(13.4,5.6),gridspec_kw={"width_ratios":[1.15,1]})
    fig.suptitle("adaptec1 三种扰动方法的搜索曲线",fontsize=18,y=.97)
    ax, zoom = axes
    for label,y,color in series:
        x = range(len(y))
        for panel in axes:
            panel.step(x,y,where="post",lw=2.05,color=color,label=label)
            panel.scatter(len(y)-1,y[-1],s=25,color=color,zorder=3)
        zoom.annotate(f"{y[-1]:,}",(len(y)-1,y[-1]),xytext=(7,0),textcoords="offset points",
                      va="center",ha="left",color=color,fontsize=10,fontweight="bold")
    ax.set(xlim=(0,12300),ylim=(582500,642500),title="全程",ylabel="历史最优宏 HPWL")
    zoom.set(xlim=(5000,13100),ylim=(584000,606000),title="后半程放大",ylabel="历史最优宏 HPWL")
    zoom.axvline(6000,ls=":",lw=1.25,color="#958d85")
    zoom.text(6100,605100,"顺序交换续跑起点",ha="left",va="center",fontsize=9,color="#756a60")
    ax.yaxis.set_major_locator(MultipleLocator(10000))
    zoom.yaxis.set_major_locator(MultipleLocator(5000))
    zoom.set_xticks([5000,6000,8000,10000,12000])
    for panel in axes:
        panel.set_xlabel("评价次数（初始化后）")
        panel.spines[["top","right"]].set_visible(False)
        panel.grid(axis="y",alpha=.20)
        for axis in (panel.xaxis,panel.yaxis):
            axis.set_major_formatter(FuncFormatter(lambda n,_: f"{n:,.0f}"))
    ax.legend(frameon=False,loc="upper right",fontsize=10)
    fig.text(.98,.026,"扰动种子 2026。曲线终止于实际评价次数。坐标交换起点 639,224，另两组起点 639,100。",
             ha="right",fontsize=9,color="#52606b")
    fig.tight_layout(rect=(0,.065,1,.92))
    fig.savefig(OUT/"three_methods_best_hpwl_by_evaluation_updated.png",dpi=210,facecolor="white")
    plt.close(fig)
    best = series[1][1]
    assert sum(int(v["accepted"]) for v in order)==summary["accepted"]
    print(json.dumps(dict(final=best[-1],checkpoint=best[6000],additional_improvement=best[6000]-best[-1],
          last_best_at=best.index(best[-1]),additional_accepted=sum(int(v["accepted"]) for v in order[6000:]),
          additional_seconds=summary["additional_seconds"],checkpoints={n:best[n] for n in (6000,7000,8000,9000)},
          final_points={label:[len(y)-1,y[-1]] for label,y,_ in series},
          same_budget_9000={label:y[9000] for label,y,_ in series}),ensure_ascii=False))


if __name__=="__main__":
    main()
