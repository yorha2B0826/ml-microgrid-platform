import { createApp } from 'vue'
import { createRouter, createWebHashHistory } from 'vue-router'
import App from './App.vue'
import OverviewView from './views/OverviewView.vue'
import './style.css'

createApp(App).use(createRouter({
  history: createWebHashHistory(),
  routes: [
    { path: '/', component: OverviewView },
    { path: '/profiles', component: () => import('./views/ProfilesView.vue') },
    { path: '/prediction', component: () => import('./views/PredictionView.vue') },
    { path: '/dispatch', component: () => import('./views/DispatchView.vue') },
  ],
  scrollBehavior: () => ({ top: 0 }),
})).mount('#app')
