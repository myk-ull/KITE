// Train the L2F (Learning to Fly in Seconds) hover policy exactly like
// learning-to-fly/src/training.cpp (training_benchmark config: no logging/checkpoints in the timed part),
// then evaluate the trained actor deterministically in the L2F evaluation environment:
//   (a) from a perfect hover state at the origin (target), 10 s,
//   (b) from 100 random initial states drawn by the env's own sample_initial_state (up to 90 deg tilt), 5 s.
// Writes refs/l2f/hover_eval/out/hover_traj.csv (t, pos, quat wxyz, vel, omega, normalized action).
//
// Build/run: see refs/README.md (refs/l2f/hover_eval/build.sh).
#define LEARNING_TO_FLY_IN_SECONDS_BENCHMARK
#include "training.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>

int main(int argc, char** argv){
    using namespace learning_to_fly::config;
    using CONFIG = learning_to_fly::config::Config<learning_to_fly::config::DEFAULT_ABLATION_SPEC>;
    using T = typename CONFIG::T;
    using TI = typename CONFIG::TI;
    using ENV = typename CONFIG::ENVIRONMENT_EVALUATION;
    TI seed = argc > 1 ? std::atoi(argv[1]) : 0;
    std::string out_dir = argc > 2 ? argv[2] : "out";
    std::filesystem::create_directories(out_dir);

    auto start = std::chrono::high_resolution_clock::now();
    learning_to_fly::TrainingState<CONFIG> ts;
    learning_to_fly::init(ts, seed);
    for(TI step_i=0; step_i < CONFIG::STEP_LIMIT; step_i++){
        learning_to_fly::step(ts);
    }
    auto end = std::chrono::high_resolution_clock::now();
    double train_s = std::chrono::duration_cast<std::chrono::duration<double>>(end - start).count();
    std::printf("TRAINING_SECONDS %.3f (seed %d, %d env steps)\n", train_s, (int)seed, (int)CONFIG::STEP_LIMIT);

    typename decltype(ts.actor_critic.actor)::template DoubleBuffer<1> buf;
    rlt::malloc(ts.device, buf);
    rlt::MatrixDynamic<rlt::matrix::Specification<T, TI, 1, ENV::OBSERVATION_DIM>> obs;
    rlt::MatrixDynamic<rlt::matrix::Specification<T, TI, 1, ENV::ACTION_DIM>> act;
    rlt::malloc(ts.device, obs);
    rlt::malloc(ts.device, act);
    auto& env = ts.env_eval;
    T dt = env.parameters.integration.dt;
    auto rng = rlt::random::default_engine(typename CONFIG::DEVICE::SPEC::RANDOM(), 12345);

    auto rollout = [&](typename ENV::State state, TI n_steps, FILE* f, T& final_pos_err, T& final_tilt_deg, bool& term){
        typename ENV::State next;
        term = false;
        for(TI i = 0; i < n_steps; i++){
            rlt::observe(ts.device, env, state, obs, rng);
            rlt::evaluate(ts.device, ts.actor_critic.actor, obs, act, buf);
            if(f){
                std::fprintf(f, "%.4f", i*dt);
                for(int k=0;k<3;k++) std::fprintf(f, ",%.6f", state.position[k]);
                for(int k=0;k<4;k++) std::fprintf(f, ",%.6f", state.orientation[k]);
                for(int k=0;k<3;k++) std::fprintf(f, ",%.6f", state.linear_velocity[k]);
                for(int k=0;k<3;k++) std::fprintf(f, ",%.6f", state.angular_velocity[k]);
                for(int k=0;k<4;k++) std::fprintf(f, ",%.6f", rlt::get(act, 0, k));
                std::fprintf(f, "\n");
            }
            rlt::step(ts.device, env, state, act, next, rng);
            state = next;
            if(rlt::terminated(ts.device, env, state, rng)){ term = true; break; }
        }
        final_pos_err = std::sqrt(state.position[0]*state.position[0] + state.position[1]*state.position[1] + state.position[2]*state.position[2]);
        // tilt = angle between body z and world z; body z world-z component = 1 - 2(qx^2+qy^2)
        T qw = state.orientation[0], qx = state.orientation[1], qy = state.orientation[2];
        T cz = 1 - 2*(qx*qx + qy*qy);
        (void)qw;
        final_tilt_deg = std::acos(std::fmax(-1.0f, std::fmin(1.0f, cz))) * 180.0 / M_PI;
    };

    // (a) hover start
    {
        typename ENV::State s;
        rlt::initial_state(ts.device, env, s);
        FILE* f = std::fopen((std::filesystem::path(out_dir) / "hover_traj.csv").c_str(), "w");
        std::fprintf(f, "t,x,y,z,qw,qx,qy,qz,vx,vy,vz,wx,wy,wz,a0,a1,a2,a3\n");
        T pe, tilt; bool term;
        rollout(s, (TI)(10.0/dt), f, pe, tilt, term);
        std::fclose(f);
        std::printf("HOVER_FROM_REST 10s: final |pos err| = %.4f m, tilt = %.2f deg, terminated = %d (dt=%.4f)\n", pe, tilt, (int)term, dt);
    }
    // (b) random initial states
    {
        int n = 100, n_ok = 0, n_term = 0; double mean_pe = 0;
        for(int i=0;i<n;i++){
            typename ENV::State s;
            rlt::sample_initial_state(ts.device, env, s, rng);
            T pe, tilt; bool term;
            rollout(s, (TI)(5.0/dt), nullptr, pe, tilt, term);
            if(term) n_term++;
            else { mean_pe += pe; if(pe < 0.1 && tilt < 10) n_ok++; }
        }
        std::printf("RANDOM_INIT 100 x 5s: recovered (|pos err|<0.1 m & tilt<10 deg at 5 s) = %d/100, terminated = %d, mean final pos err (non-terminated) = %.4f m\n",
            n_ok, n_term, n - n_term > 0 ? mean_pe / (n - n_term) : -1.0);
    }
    return 0;
}
