import { createRouter, createWebHistory } from "vue-router";
import RegimeView from "@/views/RegimeView.vue";
import FactorsView from "@/views/FactorsView.vue";
import BacktestView from "@/views/BacktestView.vue";
import DiagnoseView from "@/views/DiagnoseView.vue";

const router = createRouter({
  history: createWebHistory(),
  routes: [
    { path: "/", redirect: "/backtest" },
    { path: "/regime", name: "regime", component: RegimeView },
    { path: "/factors", name: "factors", component: FactorsView },
    { path: "/backtest", name: "backtest", component: BacktestView },
    { path: "/diagnose", name: "diagnose", component: DiagnoseView },
  ],
});

export default router;
