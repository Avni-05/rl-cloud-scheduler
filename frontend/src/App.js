import React, { useState, useEffect } from 'react';
import axios from 'axios';
import { Play, RotateCcw, Settings, Zap, Scale, Cpu, TrendingUp } from 'lucide-react';
import { LineChart, Line, BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from 'recharts';
import './index.css';

const API_BASE_URL = 'http://localhost:5000/api';

function App() {
  const [jobs, setJobs] = useState([]);
  const [traces, setTraces] = useState([]);
  const [currentTrace, setCurrentTrace] = useState(0);
  const [schedulerType, setSchedulerType] = useState('DQN');
  const [isRunning, setIsRunning] = useState(false);
  const [isTraining, setIsTraining] = useState(false);
  const [quantum, setQuantum] = useState(5);
  const [results, setResults] = useState(null);
  const [comparison, setComparison] = useState(null);
  const [policy, setPolicy] = useState({ performance: 0.5, fairness: 0.3, energy: 0.2 });
  const [modelStatus, setModelStatus] = useState({ is_trained: false });
  const [trainingStatus, setTrainingStatus] = useState('');

  useEffect(() => {
    loadJobTraces();
    checkModelStatus();
  }, []);

  const loadJobTraces = async () => {
    try {
      const response = await axios.get(`${API_BASE_URL}/job-traces`);
      setTraces(response.data.traces);
      if (response.data.traces.length > 0) {
        setJobs(response.data.traces[0]);
      }
    } catch (error) {
      console.error('Error loading traces:', error);
    }
  };

  const checkModelStatus = async () => {
    try {
      const response = await axios.get(`${API_BASE_URL}/model-status`);
      setModelStatus(response.data);
      if (response.data.is_trained) {
        setTrainingStatus('✓ Model trained and ready');
      }
    } catch (error) {
      console.error('Error checking model status:', error);
    }
  };

  const trainModel = async () => {
    setIsTraining(true);
    setTrainingStatus('Training DQN model... (this may take a few minutes)');
    
    try {
      const response = await axios.post(`${API_BASE_URL}/train`, {
        num_episodes: 30,
        policy_weights: policy
      });
      
      if (response.data.success) {
        setTrainingStatus('✓ Training complete! Model ready for deployment.');
        await checkModelStatus();
      } else {
        setTrainingStatus('❌ Training failed');
      }
    } catch (error) {
      console.error('Error training model:', error);
      setTrainingStatus('❌ Error during training');
    } finally {
      setIsTraining(false);
    }
  };

  const runScheduler = async () => {
    setIsRunning(true);
    
    try {
      const response = await axios.post(`${API_BASE_URL}/simulate`, {
        scheduler_type: schedulerType,
        trace_index: currentTrace,
        quantum: quantum,
        policy_weights: policy
      });
      
      if (response.data.success) {
        setResults(response.data.results);
      }
    } catch (error) {
      console.error('Error running simulation:', error);
      alert(`Error: ${error.response?.data?.error || 'Simulation failed'}`);
    } finally {
      setIsRunning(false);
    }
  };

  const runComparison = async () => {
    setIsRunning(true);
    
    try {
      const response = await axios.post(`${API_BASE_URL}/compare`, {
        trace_index: currentTrace,
        quantum: quantum,
        policy_weights: policy,
        schedulers: ['FCFS', 'SJF', 'RR', 'Priority', 'DQN', 'PPO']
      });
      
      if (response.data.success) {
        const compData = Object.keys(response.data.results).map(sched => ({
          name: sched,
          avgWait: parseFloat(response.data.results[sched].metrics.avgWaitingTime),
          avgTurnaround: parseFloat(response.data.results[sched].metrics.avgTurnaroundTime),
          throughput: parseFloat(response.data.results[sched].metrics.throughput) * 1000,
          fairness: parseFloat(response.data.results[sched].metrics.fairness) * 100,
          energy: parseFloat(response.data.results[sched].metrics.energyConsumption)
        }));
        setComparison(compData);
      }
    } catch (error) {
      console.error('Error running comparison:', error);
      alert(`Error: ${error.response?.data?.error || 'Comparison failed'}`);
    } finally {
      setIsRunning(false);
    }
  };

  const reset = () => {
    setResults(null);
    setComparison(null);
    setCurrentTrace(0);
    setJobs(traces[0]);
  };

  const loadTrace = (idx) => {
    setCurrentTrace(idx);
    setJobs(traces[idx]);
    setResults(null);
    setComparison(null);
  };

  const getJobColor = (type) => {
    if (type === 'CPU') return 'bg-red-500';
    if (type === 'IO') return 'bg-blue-500';
    return 'bg-purple-500';
  };

  const getJobBorderColor = (type) => {
    if (type === 'CPU') return 'border-red-500';
    if (type === 'IO') return 'border-blue-500';
    return 'border-purple-500';
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-900 via-slate-800 to-slate-900 text-white">
      <div className="container mx-auto px-4 py-6">
        {/* Header */}
        <div className="mb-8 text-center">
          <h1 className="text-4xl font-bold mb-2 bg-clip-text text-transparent bg-gradient-to-r from-cyan-400 to-blue-500">
            RL-Enhanced Cloud Job Scheduler
          </h1>
          <p className="text-slate-400">Deep Q-Network with PyTorch • Multi-Queue Scheduling • Energy Optimization</p>
        </div>

        {/* Main Grid */}
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6 mb-6">
          {/* Control Panel */}
          <div className="lg:col-span-1 bg-slate-800 rounded-lg p-6 border border-slate-700">
            <h2 className="text-xl font-semibold mb-4 flex items-center gap-2">
              <Settings className="w-5 h-5" /> Control Panel
            </h2>
            
            <div className="space-y-4">
              <div>
                <label className="block text-sm mb-2">Scheduler Algorithm</label>
                <select 
                  value={schedulerType}
                  onChange={(e) => setSchedulerType(e.target.value)}
                  className="w-full bg-slate-700 rounded px-3 py-2 border border-slate-600 focus:outline-none focus:ring-2 focus:ring-cyan-500"
                >
                  <option value="FCFS">FCFS (First-Come-First-Served)</option>
                  <option value="SJF">SJF (Shortest Job First)</option>
                  <option value="RR">Round Robin</option>
                  <option value="Priority">Priority Scheduling</option>
                  <option value="DQN">DQN (Deep Q-Learning)</option>
                  <option value="PPO">PPO Heuristic</option>
                </select>
              </div>

              {schedulerType === 'RR' && (
                <div>
                  <label className="block text-sm mb-2">Time Quantum: {quantum}</label>
                  <input 
                    type="range" 
                    min="2" 
                    max="10" 
                    value={quantum}
                    onChange={(e) => setQuantum(parseInt(e.target.value))}
                    className="w-full accent-cyan-500"
                  />
                </div>
              )}

              <div>
                <label className="block text-sm mb-2">
                  Job Trace: Episode {currentTrace + 1} / {traces.length}
                </label>
                <input 
                  type="range" 
                  min="0" 
                  max={traces.length - 1} 
                  value={currentTrace}
                  onChange={(e) => loadTrace(parseInt(e.target.value))}
                  className="w-full accent-cyan-500"
                />
              </div>

              {/* Policy Sliders */}
              <div className="border-t border-slate-700 pt-4">
                <label className="block text-sm mb-3 items-center gap-2">
                  <TrendingUp className="w-4 h-4" /> Policy Objectives
                </label>
                
                <div className="space-y-3">
                  <div>
                    <div className="flex justify-between text-xs mb-1">
                      <span className="flex items-center gap-1">
                        <Cpu className="w-3 h-3" /> Performance
                      </span>
                      <span>{(policy.performance * 100).toFixed(0)}%</span>
                    </div>
                    <input 
                      type="range" 
                      min="0" 
                      max="100" 
                      value={policy.performance * 100}
                      onChange={(e) => setPolicy({...policy, performance: parseInt(e.target.value) / 100})}
                      className="w-full accent-green-500"
                    />
                  </div>

                  <div>
                    <div className="flex justify-between text-xs mb-1">
                      <span className="flex items-center gap-1">
                        <Scale className="w-3 h-3" /> Fairness
                      </span>
                      <span>{(policy.fairness * 100).toFixed(0)}%</span>
                    </div>
                    <input 
                      type="range" 
                      min="0" 
                      max="100" 
                      value={policy.fairness * 100}
                      onChange={(e) => setPolicy({...policy, fairness: parseInt(e.target.value) / 100})}
                      className="w-full accent-purple-500"
                    />
                  </div>

                  <div>
                    <div className="flex justify-between text-xs mb-1">
                      <span className="flex items-center gap-1">
                        <Zap className="w-3 h-3" /> Energy
                      </span>
                      <span>{(policy.energy * 100).toFixed(0)}%</span>
                    </div>
                    <input 
                      type="range" 
                      min="0" 
                      max="100" 
                      value={policy.energy * 100}
                      onChange={(e) => setPolicy({...policy, energy: parseInt(e.target.value) / 100})}
                      className="w-full accent-yellow-500"
                    />
                  </div>
                </div>
              </div>

              {/* Action Buttons */}
              <div className="border-t border-slate-700 pt-4 space-y-2">
                {schedulerType === 'DQN' && !modelStatus.is_trained && (
                  <button
                    onClick={trainModel}
                    disabled={isTraining}
                    className="w-full bg-gradient-to-r from-purple-600 to-pink-600 hover:from-purple-700 hover:to-pink-700 disabled:opacity-50 disabled:cursor-not-allowed px-4 py-2 rounded font-medium transition"
                  >
                    {isTraining ? 'Training...' : 'Train DQN Model'}
                  </button>
                )}
                
                {trainingStatus && (
                  <div className={`text-xs p-2 rounded ${trainingStatus.startsWith('✓') ? 'bg-green-900 text-green-300' : trainingStatus.startsWith('❌') ? 'bg-red-900 text-red-300' : 'bg-slate-900 text-cyan-400'}`}>
                    {trainingStatus}
                  </div>
                )}

                <button
                  onClick={runScheduler}
                  disabled={isRunning || (schedulerType === 'DQN' && !modelStatus.is_trained)}
                  className="w-full bg-gradient-to-r from-cyan-600 to-blue-600 hover:from-cyan-700 hover:to-blue-700 disabled:opacity-50 disabled:cursor-not-allowed px-4 py-2 rounded font-medium transition flex items-center justify-center gap-2"
                >
                  <Play className="w-4 h-4" /> {isRunning ? 'Running...' : 'Run Simulation'}
                </button>

                <button
                  onClick={runComparison}
                  disabled={isRunning || !modelStatus.is_trained}
                  className="w-full bg-gradient-to-r from-green-600 to-emerald-600 hover:from-green-700 hover:to-emerald-700 disabled:opacity-50 disabled:cursor-not-allowed px-4 py-2 rounded font-medium transition"
                >
                  Compare All Schedulers
                </button>

                <button
                  onClick={reset}
                  className="w-full bg-slate-700 hover:bg-slate-600 px-4 py-2 rounded font-medium transition flex items-center justify-center gap-2"
                >
                  <RotateCcw className="w-4 h-4" /> Reset
                </button>
              </div>
            </div>
          </div>

          {/* Job Queue & Metrics */}
          <div className="lg:col-span-2 space-y-6">
            {/* Job Queue */}
            <div className="bg-slate-800 rounded-lg p-6 border border-slate-700">
              <h2 className="text-xl font-semibold mb-4">Job Queue ({jobs.length} jobs)</h2>
              <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 gap-2 max-h-64 overflow-y-auto">
                {jobs.map((job, idx) => (
                  <div key={idx} className={`${getJobColor(job.type)} bg-opacity-20 border-l-4 ${getJobBorderColor(job.type)} p-3 rounded`}>
                    <div className="text-xs font-mono">
                      <div className="font-bold">Job {job.id}</div>
                      <div className="text-slate-300">{job.type}</div>
                      <div className="text-slate-400">D: {job.duration}t</div>
                      <div className="text-slate-400">P: {job.priority}</div>
                      <div className="text-slate-400 text-xs">CPU: {job.cpu_demand}</div>
                      <div className="text-slate-400 text-xs">Mem: {job.memory_demand}</div>
                    </div>
                  </div>
                ))}
              </div>
            </div>

            {/* Performance Metrics */}
            {results && (
              <div className="bg-slate-800 rounded-lg p-6 border border-slate-700">
                <h2 className="text-xl font-semibold mb-4">Performance Metrics</h2>
                <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
                  <div className="bg-slate-900 rounded-lg p-4">
                    <div className="text-xs text-slate-400 mb-1">Avg Wait Time</div>
                    <div className="text-2xl font-bold text-cyan-400">{results.metrics.avgWaitingTime}t</div>
                  </div>
                  <div className="bg-slate-900 rounded-lg p-4">
                    <div className="text-xs text-slate-400 mb-1">Avg Turnaround</div>
                    <div className="text-2xl font-bold text-blue-400">{results.metrics.avgTurnaroundTime}t</div>
                  </div>
                  <div className="bg-slate-900 rounded-lg p-4">
                    <div className="text-xs text-slate-400 mb-1">Throughput</div>
                    <div className="text-2xl font-bold text-green-400">{results.metrics.throughput}</div>
                  </div>
                  <div className="bg-slate-900 rounded-lg p-4">
                    <div className="text-xs text-slate-400 mb-1">Fairness</div>
                    <div className="text-2xl font-bold text-purple-400">{results.metrics.fairness}</div>
                  </div>
                </div>
              </div>
            )}
          </div>
        </div>

        {/* Charts */}
        {results && (
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 mb-6">
            {/* Timeline */}
            <div className="bg-slate-800 rounded-lg p-6 border border-slate-700">
              <h2 className="text-xl font-semibold mb-4">Timeline Metrics</h2>
              <ResponsiveContainer width="100%" height={250}>
                <LineChart data={results.timeline}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#374151" />
                  <XAxis dataKey="time" stroke="#9ca3af" />
                  <YAxis stroke="#9ca3af" />
                  <Tooltip contentStyle={{ backgroundColor: '#1e293b', border: '1px solid #475569' }} />
                  <Legend />
                  <Line type="monotone" dataKey="readyQueue" stroke="#06b6d4" name="Queue" />
                  <Line type="monotone" dataKey="running" stroke="#10b981" name="Running" />
                  <Line type="monotone" dataKey="completed" stroke="#8b5cf6" name="Completed" />
                </LineChart>
              </ResponsiveContainer>
            </div>

            {/* Resource Utilization */}
            <div className="bg-slate-800 rounded-lg p-6 border border-slate-700">
              <h2 className="text-xl font-semibold mb-4">Resource & Energy</h2>
              <ResponsiveContainer width="100%" height={250}>
                <LineChart data={results.timeline}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#374151" />
                  <XAxis dataKey="time" stroke="#9ca3af" />
                  <YAxis stroke="#9ca3af" />
                  <Tooltip contentStyle={{ backgroundColor: '#1e293b', border: '1px solid #475569' }} />
                  <Legend />
                  <Line type="monotone" dataKey="cpuUtil" stroke="#f59e0b" name="CPU %" />
                  <Line type="monotone" dataKey="energy" stroke="#ef4444" name="Energy" />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
        )}

        {/* Comparison Charts */}
        {comparison && (
          <div className="space-y-6">
            <div className="bg-slate-800 rounded-lg p-6 border border-slate-700">
              <h2 className="text-xl font-semibold mb-4">Scheduler Comparison</h2>
              <ResponsiveContainer width="100%" height={300}>
                <BarChart data={comparison}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#374151" />
                  <XAxis dataKey="name" stroke="#9ca3af" />
                  <YAxis stroke="#9ca3af" />
                  <Tooltip contentStyle={{ backgroundColor: '#1e293b', border: '1px solid #475569' }} />
                  <Legend />
                  <Bar dataKey="avgWait" fill="#06b6d4" name="Avg Wait Time" />
                  <Bar dataKey="fairness" fill="#8b5cf6" name="Fairness Score" />
                  <Bar dataKey="energy" fill="#fbbf24" name="Energy" />
                </BarChart>
              </ResponsiveContainer>
            </div>

            {/* Comparison Table */}
            <div className="bg-slate-800 rounded-lg p-6 border border-slate-700">
              <h2 className="text-xl font-semibold mb-4">Performance Summary</h2>
              <div className="overflow-x-auto">
                <table className="w-full text-sm">
                  <thead className="bg-slate-900">
                    <tr>
                      <th className="px-4 py-3 text-left">Algorithm</th>
                      <th className="px-4 py-3 text-right">Avg Wait</th>
                      <th className="px-4 py-3 text-right">Throughput</th>
                      <th className="px-4 py-3 text-right">Fairness</th>
                      <th className="px-4 py-3 text-right">Energy</th>
                    </tr>
                  </thead>
                  <tbody>
                    {comparison.map((item, idx) => (
                      <tr key={idx} className="border-t border-slate-700 hover:bg-slate-700">
                        <td className="px-4 py-3 font-medium">{item.name}</td>
                        <td className="px-4 py-3 text-right">{item.avgWait.toFixed(2)}</td>
                        <td className="px-4 py-3 text-right">{item.throughput.toFixed(2)}</td>
                        <td className="px-4 py-3 text-right">{item.fairness.toFixed(2)}</td>
                        <td className="px-4 py-3 text-right">{item.energy.toFixed(2)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

export default App;