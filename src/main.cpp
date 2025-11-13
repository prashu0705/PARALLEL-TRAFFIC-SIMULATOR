#include <iostream>
#include <vector>
#include <string>
#include <list>
#include <fstream>
#include <sstream>
#include <mpi.h>
#include <omp.h>
#include <algorithm>
#include <random>
#include <map>
#include <memory>

enum VehicleType {
    CAR,
    BUS,
    AUTO_RICKSHAW,
    TWO_WHEELER
};

enum TrafficLightState {
    GREEN,
    RED
};

// Represents an intersection in the city
class Intersection {
public:
    int id;
    double x, y;
    TrafficLightState traffic_light_state;
    int pedestrians;
};

// Represents a road connecting two intersections
class Road {
public:
    int id;
    int start_id;
    int end_id;
    double length; // in meters
    double speed_limit; // in m/s
    int max_cars;
    int num_cars; // Current number of cars on the road
};

// Data structure for MPI communication
struct CarData {
    int id;
    int type;
    int current_intersection_id;
    int current_road_id;
    double position_on_road;
    double speed;
    int route_dest; // For simplicity, route is just start -> dest
};


// Represents a car in the simulation
class Car {
public:
    int id;
    VehicleType type;
    std::list<int> route;
    int current_intersection_id;
    int current_road_id;
    double position_on_road;
    double speed;

    Car(const CarData& data) {
        id = data.id;
        type = (VehicleType)data.type;
        current_intersection_id = data.current_intersection_id;
        current_road_id = data.current_road_id;
        position_on_road = data.position_on_road;
        speed = data.speed;
        if (data.route_dest != -1) {
            route.push_back(data.route_dest);
        }
    }

    Car() = default;

    void update_position(double time_step, const std::map<int, Road>& roads_map, std::map<int, Intersection>& intersections_map);
};

// Represents the city map and simulation state
class City {
public:
    std::map<int, Intersection> intersections;
    std::map<int, Road> roads;
    std::vector<Car> local_cars;
    int rank;
    int world_size;
    MPI_Datatype car_mpi_type;

    City(int rank, int world_size) : rank(rank), world_size(world_size) {
        if (world_size > 1) {
            define_mpi_car_type();
        }
    }
    ~City() {
        if (world_size > 1 && car_mpi_type != MPI_DATATYPE_NULL) {
            MPI_Type_free(&car_mpi_type);
        }
    }

    void load_map_from_file(const std::string& city_name);
    void distribute_cars(int num_vehicles);
    int get_process_for_road(int road_id) const {
        return road_id % world_size;
    }

private:
    void define_mpi_car_type();
};

void City::load_map_from_file(const std::string& city_name) {
    std::vector<char> intersection_data, road_data;
    int intersection_size = 0, road_size = 0;

    if (rank == 0) {
        std::ifstream intersections_file("../data/" + city_name + "/intersections.csv");
        std::string contents((std::istreambuf_iterator<char>(intersections_file)), std::istreambuf_iterator<char>());
        intersection_data.assign(contents.begin(), contents.end());
        intersection_size = intersection_data.size();

        std::ifstream roads_file("../data/" + city_name + "/roads.csv");
        contents.assign((std::istreambuf_iterator<char>(roads_file)), std::istreambuf_iterator<char>());
        road_data.assign(contents.begin(), contents.end());
        road_size = road_data.size();
    }

    if(world_size > 1) {
        MPI_Bcast(&intersection_size, 1, MPI_INT, 0, MPI_COMM_WORLD);
        intersection_data.resize(intersection_size);
        MPI_Bcast(intersection_data.data(), intersection_size, MPI_CHAR, 0, MPI_COMM_WORLD);

        MPI_Bcast(&road_size, 1, MPI_INT, 0, MPI_COMM_WORLD);
        road_data.resize(road_size);
        MPI_Bcast(road_data.data(), road_size, MPI_CHAR, 0, MPI_COMM_WORLD);
    }


    std::stringstream intersections_stream(std::string(intersection_data.begin(), intersection_data.end()));
    std::string line;
    std::getline(intersections_stream, line); // Skip header
    while (std::getline(intersections_stream, line)) {
        std::stringstream ss(line);
        std::string field;
        Intersection i;
        std::getline(ss, field, ','); i.id = std::stoi(field);
        std::getline(ss, field, ','); i.x = std::stod(field);
        std::getline(ss, field, ','); i.y = std::stod(field);
        i.traffic_light_state = GREEN;
        i.pedestrians = 0;
        intersections[i.id] = i;
    }

    std::stringstream roads_stream(std::string(road_data.begin(), road_data.end()));
    std::getline(roads_stream, line); // Skip header
    while (std::getline(roads_stream, line)) {
        std::stringstream ss(line);
        std::string field;
        Road r;
        std::getline(ss, field, ','); r.id = std::stoi(field);
        std::getline(ss, field, ','); r.start_id = std::stoi(field);
        std::getline(ss, field, ','); r.end_id = std::stoi(field);
        std::getline(ss, field, ','); r.length = std::stod(field);
        std::getline(ss, field, ','); r.speed_limit = std::stod(field);
        std::getline(ss, field, ','); r.max_cars = std::stoi(field);
        r.num_cars = 0;
        roads[r.id] = r;
    }
}

void City::distribute_cars(int num_vehicles) {
    if (rank == 0) {
        if (roads.empty() || intersections.empty()) {
            std::cerr << "Rank 0: Map not loaded correctly. Aborting car distribution." << std::endl;
            if(world_size > 1) MPI_Abort(MPI_COMM_WORLD, 1);
            else exit(1);
        }

        std::vector<CarData> all_cars_data;
        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_int_distribution<> type_dis(0, 3);
        std::uniform_int_distribution<> road_dis(0, roads.size() - 1);

        for (int i = 0; i < num_vehicles; ++i) {
            CarData car_data;
            car_data.id = i;
            car_data.type = type_dis(gen);
             switch(car_data.type) {
                case CAR: car_data.speed = 13.89; break;
                case BUS: car_data.speed = 11.11; break;
                case AUTO_RICKSHAW: car_data.speed = 8.33; break;
                case TWO_WHEELER: car_data.speed = 16.67; break;
            }
            car_data.current_road_id = road_dis(gen);
            car_data.current_intersection_id = -1;
            car_data.position_on_road = 0.0;
            car_data.route_dest = intersections.size() - 1;
            all_cars_data.push_back(car_data);
        }

        if (world_size > 1) {
            std::vector<std::vector<CarData>> cars_for_process(world_size);
            for(const auto& car_data : all_cars_data) {
                cars_for_process[get_process_for_road(car_data.current_road_id)].push_back(car_data);
            }

            for(int i = 1; i < world_size; ++i) {
                int count = cars_for_process[i].size();
                MPI_Send(&count, 1, MPI_INT, i, 0, MPI_COMM_WORLD);
                MPI_Send(cars_for_process[i].data(), count, car_mpi_type, i, 1, MPI_COMM_WORLD);
            }

            for(const auto& car_data : cars_for_process[0]) {
                local_cars.emplace_back(car_data);
            }
        } else {
             for(const auto& car_data : all_cars_data) {
                local_cars.emplace_back(car_data);
            }
        }


    } else {
        int count;
        MPI_Recv(&count, 1, MPI_INT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        std::vector<CarData> received_cars(count);
        MPI_Recv(received_cars.data(), count, car_mpi_type, 0, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

        for(const auto& car_data : received_cars) {
            local_cars.emplace_back(car_data);
        }
    }
    if (world_size > 1) MPI_Barrier(MPI_COMM_WORLD);
}


void Car::update_position(double time_step, const std::map<int, Road>& roads_map, std::map<int, Intersection>& intersections_map) {
    if (current_road_id == -1) {
        if (!route.empty()) {
            int next_dest_id = route.front();
            for (const auto& pair : roads_map) {
                if (pair.second.start_id == current_intersection_id && pair.second.end_id == next_dest_id) {
                    if (intersections_map.at(current_intersection_id).traffic_light_state == GREEN && intersections_map.at(current_intersection_id).pedestrians == 0) {
                        current_road_id = pair.second.id;
                    }
                    break;
                }
            }
        }
        return;
    }

    const Road& current_road = roads_map.at(current_road_id);
    double congestion_factor = 1.0 - (double)current_road.num_cars / current_road.max_cars;
    double effective_speed = speed * congestion_factor;

    double distance_to_move = effective_speed * time_step;
    double remaining_road_length = current_road.length * (1.0 - position_on_road);

    if (distance_to_move >= remaining_road_length) {
        current_intersection_id = current_road.end_id;
        current_road_id = -1;
        position_on_road = 0.0;
        route.pop_front();
    } else {
        position_on_road += distance_to_move / current_road.length;
    }
}

void City::define_mpi_car_type() {
    int lengths[7] = { 1, 1, 1, 1, 1, 1, 1 };
    MPI_Aint displacements[7];
    CarData dummy_car;
    MPI_Aint base_address;
    MPI_Get_address(&dummy_car, &base_address);
    MPI_Get_address(&dummy_car.id, &displacements[0]);
    MPI_Get_address(&dummy_car.type, &displacements[1]);
    MPI_Get_address(&dummy_car.current_intersection_id, &displacements[2]);
    MPI_Get_address(&dummy_car.current_road_id, &displacements[3]);
    MPI_Get_address(&dummy_car.position_on_road, &displacements[4]);
    MPI_Get_address(&dummy_car.speed, &displacements[5]);
    MPI_Get_address(&dummy_car.route_dest, &displacements[6]);

    for(int i = 0; i < 7; ++i) {
        displacements[i] = MPI_Aint_diff(displacements[i], base_address);
    }

    MPI_Datatype types[7] = { MPI_INT, MPI_INT, MPI_INT, MPI_INT, MPI_DOUBLE, MPI_DOUBLE, MPI_INT };
    MPI_Type_create_struct(7, lengths, displacements, types, &car_mpi_type);
    MPI_Type_commit(&car_mpi_type);
}

void exchange_boundary_cars(City& city) {
    std::vector<std::vector<CarData>> send_buffers(city.world_size);
    std::vector<Car> cars_to_keep;

    for (const auto& car : city.local_cars) {
        if (car.current_road_id != -1) {
            int dest_rank = city.get_process_for_road(car.current_road_id);
            if (dest_rank == city.rank) {
                cars_to_keep.push_back(car);
            } else {
                CarData data = {car.id, car.type, car.current_intersection_id, car.current_road_id, car.position_on_road, car.speed, car.route.empty() ? -1 : car.route.front()};
                send_buffers[dest_rank].push_back(data);
            }
        } else {
             cars_to_keep.push_back(car);
        }
    }
    city.local_cars = cars_to_keep;

    std::vector<int> send_counts(city.world_size);
    for(int i = 0; i < city.world_size; ++i) send_counts[i] = send_buffers[i].size();
    std::vector<int> recv_counts(city.world_size);
    MPI_Alltoall(send_counts.data(), 1, MPI_INT, recv_counts.data(), 1, MPI_INT, MPI_COMM_WORLD);

    std::vector<CarData> send_buffer_flat;
    std::vector<int> send_displacements(city.world_size, 0);
    int current_displacement = 0;
    for(int i=0; i<city.world_size; ++i) {
        send_displacements[i] = current_displacement;
        send_buffer_flat.insert(send_buffer_flat.end(), send_buffers[i].begin(), send_buffers[i].end());
        current_displacement += send_counts[i];
    }

    int total_recv_count = 0;
    std::vector<int> recv_displacements(city.world_size, 0);
    current_displacement = 0;
    for(int i=0; i<city.world_size; ++i) {
        recv_displacements[i] = current_displacement;
        total_recv_count += recv_counts[i];
        current_displacement += recv_counts[i];
    }
    std::vector<CarData> recv_buffer_flat(total_recv_count);

    MPI_Alltoallv(send_buffer_flat.data(), send_counts.data(), send_displacements.data(), city.car_mpi_type,
                  recv_buffer_flat.data(), recv_counts.data(), recv_displacements.data(), city.car_mpi_type,
                  MPI_COMM_WORLD);


    for(const auto& car_data : recv_buffer_flat) {
        city.local_cars.emplace_back(car_data);
    }
}

void collect_congestion_data(City& city, int step, const std::string& mode) {
    std::map<int, int> local_road_car_counts;
    for (const auto& car : city.local_cars) {
        if (car.current_road_id != -1) {
            local_road_car_counts[car.current_road_id]++;
        }
    }

    if (mode != "serial") {
        std::vector<int> global_road_car_counts(city.roads.size(), 0);
        std::vector<int> local_road_car_counts_vec(city.roads.size(), 0);
        for(const auto& pair : local_road_car_counts) {
            local_road_car_counts_vec[pair.first] = pair.second;
        }

        MPI_Reduce(local_road_car_counts_vec.data(), global_road_car_counts.data(), city.roads.size(), MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);

        if (city.rank == 0) {
            for(size_t i = 0; i < global_road_car_counts.size(); ++i) {
                city.roads.at(i).num_cars = global_road_car_counts[i];
            }
        }
    } else {
        for(auto& pair : city.roads) {
            pair.second.num_cars = local_road_car_counts[pair.first];
        }
    }


    if (city.rank == 0) {
        std::ofstream outfile("congestion_data.csv", std::ios_base::app);
        if (step == 0) {
            outfile << "step,road_id,congestion" << std::endl;
        }
        for (const auto& pair : city.roads) {
            double congestion = (double)pair.second.num_cars / pair.second.max_cars;
            outfile << step << "," << pair.first << "," << congestion << std::endl;
        }
    }
}

int main(int argc, char** argv) {
    std::string mode = "serial";
    if (argc > 1) {
        mode = argv[1];
    }

    int world_rank = 0, world_size = 1;

    if (mode != "serial") {
        MPI_Init(&argc, &argv);
        MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
        MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    }

    std::unique_ptr<City> city = std::make_unique<City>(world_rank, world_size);
    city->load_map_from_file("mumbai");
    city->distribute_cars(100);

    double time_step = 1.0;
    int simulation_steps = 100;

    for (int i = 0; i < simulation_steps; ++i) {

        collect_congestion_data(*city, i, mode);

        if (mode == "hybrid") {
            #pragma omp parallel for
            for (int j = 0; j < city->local_cars.size(); ++j) {
                city->local_cars[j].update_position(time_step, city->roads, city->intersections);
            }
        } else {
             for (int j = 0; j < city->local_cars.size(); ++j) {
                city->local_cars[j].update_position(time_step, city->roads, city->intersections);
            }
        }

        if (mode != "serial") {
            exchange_boundary_cars(*city);
            MPI_Barrier(MPI_COMM_WORLD);
        }

        if (world_rank == 0) {
            long total_cars = 0;
             if (mode != "serial") {
                std::vector<int> car_counts(world_size);
                int local_car_count = city->local_cars.size();
                MPI_Gather(&local_car_count, 1, MPI_INT, car_counts.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);
                for(int count : car_counts) total_cars += count;
            } else {
                total_cars = city->local_cars.size();
            }
            std::cout << "Step " << i + 1 << " complete. Total cars: " << total_cars << std::endl;
        } else {
             if (mode != "serial") {
                int local_car_count = city->local_cars.size();
                MPI_Gather(&local_car_count, 1, MPI_INT, nullptr, 0, MPI_INT, 0, MPI_COMM_WORLD);
            }
        }
    }

    city.reset();

    if (mode != "serial") {
        MPI_Finalize();
    }
    return 0;
}
