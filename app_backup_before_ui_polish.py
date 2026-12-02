import math

import streamlit as st
import streamlit.components.v1 as components

from backend.runtime.runtime import NeuroDriveRuntime
from backend.communication.simulation_adapter import (
    SimulationCommunicationAdapter
)
from backend.tracking.vehicle_tracker import VehicleTracker
from backend.tracking.vehicle_registry import VehicleRegistry
from backend.world.world_model import WorldModel
from backend.world.world_pipeline import WorldPipeline

from simulation.scenarios import (
    create_front_vehicle_scenario,
    create_rear_vehicle_scenario,
    create_oncoming_vehicle_scenario,
    create_crossing_vehicle_scenario,
    create_multiple_vehicle_scenario
)


# ------------------------------------------------------------
# Page configuration
# ------------------------------------------------------------

st.set_page_config(
    page_title="NeuroDrive | V2V Safety System",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ------------------------------------------------------------
# Styling
# ------------------------------------------------------------

st.markdown(
    """
    <style>

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1500px;
    }

    .neuro-title {
        font-size: 2.4rem;
        font-weight: 700;
        margin-bottom: 0.1rem;
    }

    .neuro-subtitle {
        font-size: 1rem;
        opacity: 0.70;
        margin-bottom: 1.5rem;
    }

    .section-title {
        font-size: 1.25rem;
        font-weight: 650;
        margin-top: 1rem;
        margin-bottom: 0.75rem;
    }

    .status-card {
        padding: 1rem;
        border-radius: 0.7rem;
        border: 1px solid rgba(128, 128, 128, 0.25);
        margin-bottom: 0.75rem;
    }

    .vehicle-id {
        font-size: 1.05rem;
        font-weight: 650;
    }

    .small-label {
        font-size: 0.78rem;
        opacity: 0.65;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ------------------------------------------------------------
# Scenario factory
# ------------------------------------------------------------

SCENARIOS = {
    "Front Vehicle": create_front_vehicle_scenario,
    "Rear Vehicle": create_rear_vehicle_scenario,
    "Oncoming Vehicle": create_oncoming_vehicle_scenario,
    "Crossing Vehicle": create_crossing_vehicle_scenario,
    "Multiple Vehicles": create_multiple_vehicle_scenario
}

# ------------------------------------------------------------
# 2D V2V traffic visualization
# ------------------------------------------------------------

def render_traffic_view(
    scenario,
    result=None,
    runtime=None
):
    """
    Render a 2D top-down V2V traffic view.

    Coordinates follow the NeuroDrive convention:
        +x = front
        -x = rear
        +y = left
        -y = right

    Vehicle positions and risk levels come from the
    existing simulation/runtime objects.
    """

    # --------------------------------------------------------
    # Determine vehicles to display
    # --------------------------------------------------------

    if result is not None and runtime is not None:

        vehicles = runtime.world_pipeline.get_world_vehicles()

    else:

        vehicles = scenario.vehicles

    # --------------------------------------------------------
    # Risk mapping
    # --------------------------------------------------------

    risk_levels = {}

    if result is not None:

        risk_levels = {
            vehicle_id: decision.final_risk.value
            for vehicle_id, decision
            in result.decisions.items()
        }

    # --------------------------------------------------------
    # Display dimensions
    # --------------------------------------------------------

    width = 1100
    height = 500

    center_x = 550
    center_y = 250

    # --------------------------------------------------------
    # Determine coordinate scale
    # --------------------------------------------------------

    all_x = [scenario.ego.position[0]]
    all_y = [scenario.ego.position[1]]

    for vehicle in vehicles:

        if vehicle.position is not None:

            all_x.append(vehicle.position[0])
            all_y.append(vehicle.position[1])

    max_x = max(
        max(abs(value) for value in all_x),
        30.0
    )

    max_y = max(
        max(abs(value) for value in all_y),
        20.0
    )

    scale_x = 420 / max_x
    scale_y = 170 / max_y

    scale = min(scale_x, scale_y)

    # --------------------------------------------------------
    # Coordinate conversion
    # --------------------------------------------------------

    def to_svg(position):

        x, y = position

        return (
            center_x + x * scale,
            center_y - y * scale
        )

    # --------------------------------------------------------
    # Risk styling
    # --------------------------------------------------------

    risk_colors = {
        "LOW": "#22c55e",
        "MEDIUM": "#f59e0b",
        "HIGH": "#f97316",
        "CRITICAL": "#ef4444"
    }

    # --------------------------------------------------------
    # SVG elements
    # --------------------------------------------------------

    svg_elements = []

    # Background
    svg_elements.append(
        f"""
        <rect
            x="0"
            y="0"
            width="{width}"
            height="{height}"
            rx="16"
            fill="#0b0f14"
            stroke="#26313d"
            stroke-width="1"
        />
        """
    )

    # --------------------------------------------------------
    # Grid
    # --------------------------------------------------------

    for x in range(
        int(center_x - 500),
        int(center_x + 501),
        50
    ):

        svg_elements.append(
            f"""
            <line
                x1="{x}"
                y1="50"
                x2="{x}"
                y2="450"
                stroke="#18212b"
                stroke-width="1"
            />
            """
        )

    for y in range(
        50,
        451,
        50
    ):

        svg_elements.append(
            f"""
            <line
                x1="40"
                y1="{y}"
                x2="1060"
                y2="{y}"
                stroke="#18212b"
                stroke-width="1"
            />
            """
        )

    # --------------------------------------------------------
    # Road
    # --------------------------------------------------------

    road_top = center_y - 105
    road_bottom = center_y + 105

    svg_elements.append(
        f"""
        <rect
            x="40"
            y="{road_top}"
            width="1020"
            height="{road_bottom - road_top}"
            rx="8"
            fill="#111820"
            stroke="#26313d"
            stroke-width="1"
        />
        """
    )

    # Road centre line
    svg_elements.append(
        f"""
        <line
            x1="40"
            y1="{center_y}"
            x2="1060"
            y2="{center_y}"
            stroke="#64748b"
            stroke-width="2"
            stroke-dasharray="14 12"
            opacity="0.65"
        />
        """
    )

    # Coordinate axes
    svg_elements.append(
        f"""
        <line
            x1="{center_x}"
            y1="55"
            x2="{center_x}"
            y2="445"
            stroke="#334155"
            stroke-width="1"
            stroke-dasharray="4 8"
        />

        <text
            x="1015"
            y="235"
            fill="#94a3b8"
            font-size="12"
            text-anchor="middle"
        >
            FRONT +X
        </text>

        <text
            x="85"
            y="235"
            fill="#94a3b8"
            font-size="12"
            text-anchor="middle"
        >
            REAR -X
        </text>
        """
    )

    # --------------------------------------------------------
    # Direction indicator
    # --------------------------------------------------------

    svg_elements.append(
        """
        <text
            x="75"
            y="75"
            fill="#64748b"
            font-size="12"
        >
            +Y = LEFT
        </text>

        <text
            x="75"
            y="95"
            fill="#64748b"
            font-size="12"
        >
            -Y = RIGHT
        </text>
        """
    )

    # --------------------------------------------------------
    # Ego vehicle
    # --------------------------------------------------------

    ego_x, ego_y = to_svg(
        scenario.ego.position
    )

    ego_heading = scenario.ego.heading

    heading_rad = math.radians(
        ego_heading
    )

    ego_arrow_x = (
        ego_x
        + 30 * math.cos(heading_rad)
    )

    ego_arrow_y = (
        ego_y
        - 30 * math.sin(heading_rad)
    )

    svg_elements.append(
        f"""
        <circle
            cx="{ego_x:.1f}"
            cy="{ego_y:.1f}"
            r="24"
            fill="#38bdf8"
            opacity="0.12"
        />

        <circle
            cx="{ego_x:.1f}"
            cy="{ego_y:.1f}"
            r="12"
            fill="#38bdf8"
            stroke="#e0f2fe"
            stroke-width="2"
        />

        <line
            x1="{ego_x:.1f}"
            y1="{ego_y:.1f}"
            x2="{ego_arrow_x:.1f}"
            y2="{ego_arrow_y:.1f}"
            stroke="#38bdf8"
            stroke-width="4"
            stroke-linecap="round"
        />

        <text
            x="{ego_x:.1f}"
            y="{ego_y + 42:.1f}"
            fill="#e0f2fe"
            font-size="13"
            font-weight="700"
            text-anchor="middle"
        >
            EGO
        </text>

        <text
            x="{ego_x:.1f}"
            y="{ego_y + 58:.1f}"
            fill="#7dd3fc"
            font-size="11"
            text-anchor="middle"
        >
            {ego_heading:.0f}°
        </text>
        """
    )

    # --------------------------------------------------------
    # Other vehicles
    # --------------------------------------------------------

    for vehicle in vehicles:

        if vehicle.position is None:
            continue

        vehicle_x, vehicle_y = to_svg(
            vehicle.position
        )

        vehicle_id = vehicle.vehicle_id

        risk = risk_levels.get(
            vehicle_id,
            "UNASSESSED"
        )

        risk_color = risk_colors.get(
            risk,
            "#64748b"
        )

        heading = (
            vehicle.heading
            if vehicle.heading is not None
            else 0.0
        )

        heading_rad = math.radians(
            heading
        )

        arrow_length = 28

        arrow_x = (
            vehicle_x
            + arrow_length
            * math.cos(heading_rad)
        )

        arrow_y = (
            vehicle_y
            - arrow_length
            * math.sin(heading_rad)
        )

        # Risk halo
        halo = ""

        if risk in risk_colors:

            halo = f"""
            <circle
                cx="{vehicle_x:.1f}"
                cy="{vehicle_y:.1f}"
                r="25"
                fill="{risk_color}"
                opacity="0.14"
            />
            """

        svg_elements.append(
            f"""
            {halo}

            <circle
                cx="{vehicle_x:.1f}"
                cy="{vehicle_y:.1f}"
                r="11"
                fill="{risk_color}"
                stroke="#f8fafc"
                stroke-width="1.5"
            />

            <line
                x1="{vehicle_x:.1f}"
                y1="{vehicle_y:.1f}"
                x2="{arrow_x:.1f}"
                y2="{arrow_y:.1f}"
                stroke="{risk_color}"
                stroke-width="3"
                stroke-linecap="round"
            />

            <text
                x="{vehicle_x:.1f}"
                y="{vehicle_y - 30:.1f}"
                fill="#f8fafc"
                font-size="12"
                font-weight="700"
                text-anchor="middle"
            >
                {vehicle_id}
            </text>

            <text
                x="{vehicle_x:.1f}"
                y="{vehicle_y + 32:.1f}"
                fill="{risk_color}"
                font-size="11"
                font-weight="700"
                text-anchor="middle"
            >
                {risk}
            </text>
            """
        )

    # --------------------------------------------------------
    # Legend
    # --------------------------------------------------------

    legend_items = [
        ("#38bdf8", "EGO"),
        ("#22c55e", "LOW"),
        ("#f59e0b", "MEDIUM"),
        ("#f97316", "HIGH"),
        ("#ef4444", "CRITICAL")
    ]

    legend_x = 350

    for index, (color, label) in enumerate(
        legend_items
    ):

        x = legend_x + index * 125

        svg_elements.append(
            f"""
            <circle
                cx="{x}"
                cy="475"
                r="6"
                fill="{color}"
            />

            <text
                x="{x + 12}"
                y="479"
                fill="#94a3b8"
                font-size="11"
            >
                {label}
            </text>
            """
        )

    # --------------------------------------------------------
    # Build SVG
    # --------------------------------------------------------

    svg = f"""
    <svg
        width="100%"
        viewBox="0 0 {width} {height}"
        xmlns="http://www.w3.org/2000/svg"
    >
        {''.join(svg_elements)}
    </svg>
    """

    components.html(
        svg,
        height=520,
        scrolling=False
    )

# ------------------------------------------------------------
# Relative simulation stepping
# ------------------------------------------------------------

def advance_scenario(scenario, time_step):
    """
    Advance the scenario in the ego-relative coordinate frame.

    Scenario positions represent the position of each vehicle
    relative to the ego vehicle.

    Therefore:

        relative_velocity =
            target_velocity - ego_velocity

    This keeps simulation movement consistent with the
    relative-motion and TTC calculations used by NeuroDrive.
    """

    ego_velocity = scenario.ego.velocity

    for vehicle in scenario.vehicles:

        if vehicle.position is None:
            continue

        relative_velocity = (
            vehicle.velocity[0] - ego_velocity[0],
            vehicle.velocity[1] - ego_velocity[1]
        )

        vehicle.position = (
            vehicle.position[0]
            + relative_velocity[0] * time_step,

            vehicle.position[1]
            + relative_velocity[1] * time_step
        )    



# ------------------------------------------------------------
# Runtime construction
# ------------------------------------------------------------

def create_runtime(scenario):
    """
    Build a fresh NeuroDrive runtime for a scenario.

    The UI uses the existing backend pipeline without
    duplicating any safety-processing logic.
    """

    messages = [
        vehicle.to_vehicle_message(
            ego_heading=scenario.ego.heading
        )
        for vehicle in scenario.vehicles
    ]

    communication = SimulationCommunicationAdapter(
        messages=messages
    )

    tracker = VehicleTracker()

    registry = VehicleRegistry()

    world_model = WorldModel()

    return NeuroDriveRuntime(
        WorldPipeline(
            communication=communication,
            tracker=tracker,
            registry=registry,
            world_model=world_model,
            ego=scenario.ego
        )
    )

# ------------------------------------------------------------
# Simulation cycle
# ------------------------------------------------------------

def run_simulation_step():
    """
    Advance the current scenario by one simulation step
    and process it through the complete NeuroDrive pipeline.
    """

    scenario = st.session_state.scenario
    time_step = st.session_state.time_step

    advance_scenario(
        scenario,
        time_step
    )

    st.session_state.simulation_time += time_step

    runtime = create_runtime(
        scenario
    )

    result = runtime.process_cycle(
        ego_heading=scenario.ego.heading
    )

    st.session_state.runtime = runtime
    st.session_state.cycle_result = result

# ------------------------------------------------------------
# Session state
# ------------------------------------------------------------

if "selected_scenario" not in st.session_state:
    st.session_state.selected_scenario = "Multiple Vehicles"

if "runtime" not in st.session_state:
    scenario_factory = SCENARIOS[
        st.session_state.selected_scenario
    ]

    scenario = scenario_factory()

    st.session_state.scenario = scenario
    st.session_state.runtime = create_runtime(
        scenario
    )

if "cycle_result" not in st.session_state:
    st.session_state.cycle_result = None

if "simulation_time" not in st.session_state:
    st.session_state.simulation_time = 0.0

if "time_step" not in st.session_state:
    st.session_state.time_step = 0.5

if "simulation_running" not in st.session_state:
    st.session_state.simulation_running = False


# ------------------------------------------------------------
# Header
# ------------------------------------------------------------

st.markdown(
    '<div class="neuro-title">NeuroDrive</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="neuro-subtitle">'
    'Hardware-independent Vehicle-to-Vehicle safety intelligence'
    '</div>',
    unsafe_allow_html=True
)


# ------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------

with st.sidebar:

    st.header("Simulation")

    selected_scenario = st.selectbox(
        "Traffic Scenario",
        list(SCENARIOS.keys()),
        index=list(SCENARIOS.keys()).index(
            st.session_state.selected_scenario
        )
    )

    st.caption(
        "Select a scenario and initialize the NeuroDrive "
        "processing pipeline."
    )

    if st.button(
        "Initialize Scenario",
        use_container_width=True
    ):

        scenario = SCENARIOS[
            selected_scenario
        ]()

        st.session_state.selected_scenario = (
            selected_scenario
        )

        st.session_state.scenario = scenario

        st.session_state.runtime = create_runtime(
            scenario
        )

        st.session_state.cycle_result = None
        st.session_state.simulation_time = 0.0
        st.session_state.simulation_running = False
        st.rerun()

    st.divider()

    st.subheader("System Pipeline")

    st.write("📡 V2V Communication")
    st.write("🎯 Vehicle Tracking")
    st.write("🌐 World Model")
    st.write("👁️ Perception")
    st.write("🔮 Prediction")
    st.write("⚠️ Risk Assessment")
    st.write("🧠 Decision Engine")
    st.write("🚨 Alert Engine")



@st.fragment(run_every="500ms")
def render_dashboard():
    if st.session_state.simulation_running:
        run_simulation_step()

    scenario = st.session_state.scenario
    runtime = st.session_state.runtime

    # Main controls

    control_col1, control_col2, control_col3 = st.columns(
        [1, 1, 2]
    )

    with control_col1:

        if st.button(
            "▶ Run Safety Cycle",
            type="primary",
            use_container_width=True
        ):

            # Build a fresh runtime so the current scenario
            # messages are processed exactly once.
            runtime = create_runtime(
                scenario
            )

            st.session_state.runtime = runtime

            st.session_state.cycle_result = (
                runtime.process_cycle(
                    ego_heading=scenario.ego.heading
                )
            )

    with control_col2:

        if st.button(
            "↻ Reset",
            use_container_width=True
        ):
    
            scenario = SCENARIOS[
                st.session_state.selected_scenario
            ]()

            st.session_state.scenario = scenario

            st.session_state.runtime = create_runtime(
                scenario
            )

            st.session_state.cycle_result = None
            st.session_state.simulation_time = 0.0
            st.session_state.simulation_running = False

            st.rerun()

    with control_col3:

        st.info(
            f"Active scenario: **"
            f"{scenario.name.replace('_', ' ').title()}"
            f"**"
        )


    # ------------------------------------------------------------
    # Simulation controls
    # ------------------------------------------------------------

    st.markdown(
        '<div class="section-title">Simulation Controls</div>',
        unsafe_allow_html=True
    )

    sim_col1, sim_col2, sim_col3, sim_col4 = st.columns(
        [1, 1, 1, 1]
    )

    with sim_col1:

        time_step = st.selectbox(
            "Time Step",
            options=[0.25, 0.5, 1.0],
            index=[0.25, 0.5, 1.0].index(
                st.session_state.time_step
            ),
            format_func=lambda value: f"{value:.2f} s"
        )

        st.session_state.time_step = time_step


    with sim_col2:

        if st.session_state.simulation_running:

            if st.button(
                "⏸ Pause",
                use_container_width=True
            ):
                st.session_state.simulation_running = False

        else:

            if st.button(
                "▶ Start",
                use_container_width=True
            ):
                st.session_state.simulation_running = True


    with sim_col3:

        if st.button(
            "⏭ Step Simulation",
            use_container_width=True
        ):

            st.session_state.simulation_running = False

            run_simulation_step()

    with sim_col4:

        st.metric(
            "Simulation Time",
            f"{st.session_state.simulation_time:.2f} s"
        )


    # ------------------------------------------------------------
    # Ego vehicle
    # ------------------------------------------------------------

    st.markdown(
        '<div class="section-title">Ego Vehicle</div>',
        unsafe_allow_html=True
    )

    ego_col1, ego_col2, ego_col3, ego_col4 = st.columns(4)

    with ego_col1:
        st.metric(
            "Speed",
            f"{scenario.ego.speed:.1f} km/h"
        )

    with ego_col2:
        st.metric(
            "Heading",
            f"{scenario.ego.heading:.1f}°"
        )

    with ego_col3:
        st.metric(
            "Velocity",
            f"({scenario.ego.velocity[0]:.1f}, "
            f"{scenario.ego.velocity[1]:.1f}) m/s"
        )

    with ego_col4:
        st.metric(
            "Tracked Vehicles",
            (
                len(st.session_state.cycle_result.updated_vehicles)
                if st.session_state.cycle_result
                else 0
            )
        )

    # ------------------------------------------------------------
    # 2D traffic view
    # ------------------------------------------------------------

    st.markdown(
        '<div class="section-title">V2V Traffic View</div>',
        unsafe_allow_html=True
    )

    render_traffic_view(
        scenario=scenario,
        result=st.session_state.cycle_result,
        runtime=runtime
    )


    # ------------------------------------------------------------
    # Runtime result
    # ------------------------------------------------------------

    result = st.session_state.cycle_result


    # ------------------------------------------------------------
    # Live vehicle telemetry
    # ------------------------------------------------------------

    if result is not None:

        st.markdown(
            '<div class="section-title">Live Vehicle Telemetry</div>',
            unsafe_allow_html=True
        )

        telemetry_rows = []

        for vehicle in runtime.world_pipeline.get_world_vehicles():

            vehicle_id = vehicle.vehicle_id

            situation = result.situations.get(
                vehicle_id
            )

            threat = result.threats.get(
                vehicle_id
            )

            decision = result.decisions.get(
                vehicle_id
            )

            if vehicle.position is not None:

                x = vehicle.position[0]
                y = vehicle.position[1]

            else:

                x = None
                y = None

            if vehicle.velocity is not None:

                vx = vehicle.velocity[0]
                vy = vehicle.velocity[1]

            else:

                vx = None
                vy = None

            distance = None

            if x is not None and y is not None:

                distance = math.sqrt(
                    x ** 2 + y ** 2
                )

            telemetry_rows.append(
                {
                    "Vehicle": vehicle_id,
                    "Position (m)": (
                        f"({x:.2f}, {y:.2f})"
                        if x is not None
                        else "N/A"
                    ),
                    "Velocity (m/s)": (
                        f"({vx:.2f}, {vy:.2f})"
                        if vx is not None
                        else "N/A"
                    ),
                    "Distance (m)": (
                        f"{distance:.2f}"
                        if distance is not None
                        else "N/A"
                    ),
                    "Closest Approach (m)": (
                        f"{threat.minimum_distance:.2f}"
                        if threat
                        else "N/A"
                    ),
                    "Time to Closest (s)": (
                        f"{threat.time_to_closest_approach:.2f}"
                        if threat
                        else "N/A"
                    ),
                    "Relative Position": (
                        situation.relative_position.value
                        if situation
                        else "N/A"
                    ),
                    "Motion": (
                        situation.motion_relation.value
                        if situation
                        else "N/A"
                    ),
                    "Risk": (
                        decision.final_risk.value
                        if decision
                        else "N/A"
                    )
                }
            )

        st.dataframe(
            telemetry_rows,
            use_container_width=True,
            hide_index=True
        )

    if result is None:

        st.markdown(
            '<div class="section-title">Safety Monitor</div>',
            unsafe_allow_html=True
        )

        st.info(
            "Run a safety cycle to process the selected "
            "scenario through the NeuroDrive backend."
        )

    else:

        # --------------------------------------------------------
        # High-level status
        # --------------------------------------------------------

        st.markdown(
            '<div class="section-title">Safety Monitor</div>',
            unsafe_allow_html=True
        )

        critical_count = sum(
            1
            for decision in result.decisions.values()
            if decision.final_risk.value == "CRITICAL"
        )

        high_count = sum(
            1
            for decision in result.decisions.values()
            if decision.final_risk.value == "HIGH"
        )

        medium_count = sum(
            1
            for decision in result.decisions.values()
            if decision.final_risk.value == "MEDIUM"
        )

        low_count = sum(
            1
            for decision in result.decisions.values()
            if decision.final_risk.value == "LOW"
        )

        metric1, metric2, metric3, metric4 = st.columns(4)

        with metric1:
            st.metric("CRITICAL", critical_count)

        with metric2:
            st.metric("HIGH", high_count)

        with metric3:
            st.metric("MEDIUM", medium_count)

        with metric4:
            st.metric("LOW", low_count)

        # --------------------------------------------------------
        # Vehicle assessments
        # --------------------------------------------------------

        st.markdown(
            '<div class="section-title">Vehicle Assessments</div>',
            unsafe_allow_html=True
        )

        for vehicle_id, decision in result.decisions.items():

            vehicle = runtime.world_pipeline.get_vehicle(
                vehicle_id
            )

            situation = result.situations.get(
                vehicle_id
            )

            threat = result.threats.get(
                vehicle_id
            )

            alert = result.alerts.get(
                vehicle_id
            )

            with st.container(border=True):

                header_col1, header_col2 = st.columns(
                    [3, 1]
                )

                with header_col1:

                    st.markdown(
                        f'<div class="vehicle-id">'
                        f'{vehicle_id}'
                        f'</div>',
                        unsafe_allow_html=True
                    )

                    if situation:

                        st.caption(
                            f"{situation.relative_position.value} · "
                            f"{situation.motion_relation.value} · "
                            f"{situation.heading_relation.value}"
                        )

                with header_col2:

                    st.metric(
                        "Final Risk",
                        decision.final_risk.value
                    )

                detail1, detail2, detail3, detail4 = st.columns(4)

                with detail1:

                    if vehicle and vehicle.position:

                        distance = (
                            vehicle.position[0] ** 2
                            + vehicle.position[1] ** 2
                        ) ** 0.5

                        st.metric(
                            "Distance",
                            f"{distance:.2f} m"
                        )

                with detail2:

                    if threat:

                        st.metric(
                            "Closest Approach",
                            f"{threat.minimum_distance:.2f} m"
                        )

                with detail3:

                    if threat:

                        st.metric(
                            "Time to Closest",
                            f"{threat.time_to_closest_approach:.2f} s"
                        )

                with detail4:

                    if alert:

                        st.metric(
                            "Alert",
                            alert.alert_level.value
                        )

        # --------------------------------------------------------
        # Backend pipeline summary
        # --------------------------------------------------------

        st.markdown(
            '<div class="section-title">Runtime Summary</div>',
            unsafe_allow_html=True
        )

        summary_col1, summary_col2, summary_col3 = st.columns(3)

        with summary_col1:

            st.metric(
                "Vehicles Updated",
                len(result.updated_vehicles)
            )

        with summary_col2:

            st.metric(
                "Vehicles Removed",
                len(result.removed_vehicles)
            )

        with summary_col3:

            st.metric(
                "Active Threat Assessments",
                len(result.threats)
            )
render_dashboard()