from openpilot.cereal import log

from openpilot.system.ui.widgets.scroller import NavScroller
from openpilot.selfdrive.ui.mici.widgets.button import BigParamControl, BigMultiParamToggle
from openpilot.system.ui.lib.application import gui_app
from openpilot.selfdrive.ui.layouts.settings.common import restart_needed_callback
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.selfdrive.ui.mici.layouts.settings.initial_cruise_speed import InitialCruiseSpeedButton
from openpilot.selfdrive.controls.lib.autospeed import bool_param_or_default

PERSONALITY_TO_INT = log.LongitudinalPersonality.schema.enumerants


class DrivingLayoutMici(NavScroller):
  def __init__(self):
    super().__init__()

    self._personality_toggle = BigMultiParamToggle("driving personality", "LongitudinalPersonality", ["aggressive", "standard", "relaxed"],
                                                   description="Standard is recommended.\n" +
                                                               "Aggressive follows closer, with firmer gas and braking.\n" +
                                                               "Relaxed follows at the same distance as Standard, with gentler acceleration.\n" +
                                                               "Use the steering wheel distance button on supported cars.")
    self._initial_cruise_speed = InitialCruiseSpeedButton()
    self._initial_cruise_speed.set_visible(lambda: ui_state.CP is not None and ui_state.has_longitudinal_control and not ui_state.CP.pcmCruise)
    ldw_toggle = BigParamControl("lane departure warnings", "IsLdwEnabled",
                                 description="Warn when you drift across a detected lane line.\n" +
                                             "Only above 31 mph (50 km/h), with no turn signal.")
    always_on_dm_toggle = BigParamControl("always-on driver monitor", "AlwaysOnDM", description="Monitor the driver even when openpilot is not engaged.")
    autospeed_speed_toggle = BigParamControl("speed limit from database", "AutospeedSpeedLimit",
                                             description="Limit cruise speed using recorded free-flow speeds from the autospeed database.")
    autospeed_curvature_toggle = BigParamControl("speed limit from database curvature", "AutospeedCurvatureLimit",
                                                 description="Limit cruise speed using recorded road curvature from the autospeed database.")
    autospeed_osm_toggle = BigParamControl("speed limit from osm", "AutospeedOsmSpeedLimit",
                                           description="Limit cruise speed using OpenStreetMap speed limits stored on the autospeed nodes.")
    autospeed_rec_toggle = BigParamControl("speed recommendation from optimizer", "AutospeedSpeedRec",
                                           description="Limit cruise speed using the optimizer speed recommendation stored on the autospeed nodes.")
    lane_center_toggle = BigParamControl("lane center correction", "LaneCenterCorrection",
                                         description="Nudge steering toward the lane center when the lane lines are clear.\n" +
                                                     "The driving model stays in charge. The nudge lets go for a lane change, a line that jumps, " +
                                                     "or when the model is going around something.")
    autospeed_speed_toggle.set_checked(bool_param_or_default(ui_state.params, "AutospeedSpeedLimit"))
    autospeed_curvature_toggle.set_checked(bool_param_or_default(ui_state.params, "AutospeedCurvatureLimit"))
    autospeed_osm_toggle.set_checked(bool_param_or_default(ui_state.params, "AutospeedOsmSpeedLimit"))
    autospeed_rec_toggle.set_checked(bool_param_or_default(ui_state.params, "AutospeedSpeedRec"))
    enable_openpilot = BigParamControl("enable openpilot", "OpenpilotEnabledToggle", toggle_callback=restart_needed_callback,
                                       description="Enable to use openpilot driver assistance.\n" +
                                                   "Disable to use your car's stock driver assistance.")

    self._scroller.add_widgets([
      self._personality_toggle,
      self._initial_cruise_speed,
      autospeed_speed_toggle,
      autospeed_curvature_toggle,
      autospeed_osm_toggle,
      autospeed_rec_toggle,
      lane_center_toggle,
      always_on_dm_toggle,
      ldw_toggle,
      enable_openpilot,
    ])

    # Toggle lists
    self._refresh_toggles = (
      ("IsLdwEnabled", ldw_toggle),
      ("AlwaysOnDM", always_on_dm_toggle),
      ("AutospeedSpeedLimit", autospeed_speed_toggle),
      ("AutospeedCurvatureLimit", autospeed_curvature_toggle),
      ("AutospeedOsmSpeedLimit", autospeed_osm_toggle),
      ("AutospeedSpeedRec", autospeed_rec_toggle),
      ("LaneCenterCorrection", lane_center_toggle),
      ("OpenpilotEnabledToggle", enable_openpilot),
    )

    enable_openpilot.set_enabled(lambda: not ui_state.engaged)
    always_on_dm_toggle.set_enabled(not ui_state.params.get_bool("AlwaysOnDMLock"))

    if ui_state.params.get_bool("ShowDebugInfo"):
      gui_app.set_show_touches(True)
      gui_app.set_show_fps(True)

    ui_state.add_engaged_transition_callback(self._update_toggles)

  def _update_state(self):
    super()._update_state()

    if ui_state.sm.updated["selfdriveState"]:
      personality = PERSONALITY_TO_INT[ui_state.sm["selfdriveState"].personality]
      if personality != ui_state.personality and ui_state.started:
        self._personality_toggle.set_value(self._personality_toggle._options[personality])
      ui_state.personality = personality

  def show_event(self):
    super().show_event()
    self._update_toggles()

  def _update_toggles(self):
    ui_state.update_params()
    self._initial_cruise_speed.refresh()

    if ui_state.CP is not None:
      self._personality_toggle.set_visible(ui_state.has_longitudinal_control)

    # Refresh toggles from params to mirror external changes
    for key, item in self._refresh_toggles:
      if key.startswith("Autospeed"):
        item.set_checked(bool_param_or_default(ui_state.params, key))
      else:
        item.set_checked(ui_state.params.get_bool(key))
