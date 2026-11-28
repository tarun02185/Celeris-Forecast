import * as echarts from 'echarts/core';
import { BarChart, LineChart } from 'echarts/charts';
import { GridComponent, TooltipComponent, LegendComponent, MarkLineComponent, AriaComponent } from 'echarts/components';
import { CanvasRenderer } from 'echarts/renderers';

echarts.use([BarChart, LineChart, GridComponent, TooltipComponent, LegendComponent, MarkLineComponent, AriaComponent, CanvasRenderer]);
echarts.registerTheme('celeris', { color: ['#51606D', '#0369A1', '#00324B'], textStyle: { fontFamily: 'Plus Jakarta Sans Variable, sans-serif', color: '#41474D' }, categoryAxis: { axisLine: { lineStyle: { color: '#C1C7CE' } } }, valueAxis: { splitLine: { lineStyle: { color: '#EEEEF0' } } } });
export const initChart = (node: HTMLDivElement) => echarts.init(node, 'celeris');
