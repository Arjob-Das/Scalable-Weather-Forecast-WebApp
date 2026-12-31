from typing import Dict, List

def get_rich_recommendations(
    field_type: str,
    avg_val: float | None,
    diff_val: float,
    unit: str,
    rad_avg: float | None = None,
    rad_diff: float | None = None,
) -> Dict[str, List[str]]:
    if field_type != "wind_radiation" and avg_val is None:
        return {
            "clothing": ["Bring standard seasonal clothing."],
            "activities": ["Check real-time weather details before outdoor plans."],
            "travel": ["Exercise standard travel caution."],
            "custom_advice": [f"Forecast data is unavailable for {field_type}."],
        }
    if field_type == "temperature":
        if avg_val > 38.0:
            return {
                "clothing": ["Wear loose, lightweight clothing and apply SPF 50+ sunscreen. Cover exposed skin.", "Use a wide-brimmed hat and UV-blocking sunglasses."],
                "activities": ["Avoid direct sun exposure. Prefer air-conditioned indoor environments.", "Watch closely for signs of heat exhaustion or heatstroke; keep hydrated with electrolytes."],
                "travel": ["Avoid travel during peak heat if possible. Ensure vehicle cooling is fully operational.", "Carry extra drinking water in the vehicle and check tire pressure (blowout risk)."],
                "custom_advice": ["Severe heat warning: High risk of power grid strain. Set thermostats to 26°C.", "Agricultural warning: Irrigate crops in the evening or early morning to prevent thermal shock."]
            }
        elif avg_val > 30.0:
            return {
                "clothing": ["Wear lightweight, light-colored cotton or linen clothing to stay cool.", "Ensure solar protection (sunscreen, wide-brimmed hats)."],
                "activities": ["Limit strenuous outdoor workouts to cooler morning or late evening hours.", "Prefer indoor/low-intensity activities during peak mid-day heat."],
                "travel": ["Ensure vehicle coolant levels and air conditioning are functional before departure.", "Exercise standard travel cautions; do not leave children or pets in parked cars."],
                "custom_advice": ["High air conditioning demand. Set indoor cooling to 24-26°C to optimize grid load.", "Ensure crops are watered early to mitigate evaporative loss."]
            }
        elif avg_val < 0.0:
            return {
                "clothing": ["Wear heavy winter gear: thermal base layer, insulated winter coat, gloves, and a warm hat/scarf.", "Wear waterproof or insulated boots with thick socks."],
                "activities": ["Restrict outdoor activities to avoid hypothermia. Seek warm shelter immediately if shivering.", "Avoid prolonged exposure to freezing winds."],
                "travel": ["Drive with extreme caution. Watch for black ice on bridges and clear windows completely of frost.", "Ensure vehicle emergency kit is stocked and winter tires or chains are used if required."],
                "custom_advice": ["Hard freeze warning: High heating load on grid. Protect outdoor pipes from freezing.", "Cover sensitive crops or bring potted plants indoors to prevent frost damage."]
            }
        elif avg_val < 15.0:
            return {
                "clothing": ["Dress in multiple insulating layers, including a thermal base, sweater, and a warm hat/scarf.", "Keep hands and ears protected in the morning/evening."],
                "activities": ["Enjoy brisk outdoor walks or active sports to maintain body heat.", "Warm up properly before outdoor training."],
                "travel": ["Allow vehicle engine to warm up. Watch for patchy frost on shaded road sections.", "Exercise standard travel cautions; check heater functions."],
                "custom_advice": ["Increased heating load on the power grid. Ensure home insulation is optimal.", "Monitor frost-sensitive crops or greenhouses."]
            }
        else:
            return {
                "clothing": ["Wear comfortable seasonal layers (e.g., light shirt with a sweater or light jacket).", "Dress in breathable fabrics suitable for mild temperatures."],
                "activities": ["Excellent conditions for outdoor recreation, sports, walking, or field work.", "Enjoy standard outdoor and indoor activities."],
                "travel": ["Clear weather and standard road conditions. Exercise normal travel precautions.", "No specific travel constraints are expected."],
                "custom_advice": ["Optimal climate conditions. Power grid and agriculture operations can follow normal routines.", "No specific sector warnings are active."]
            }
    elif field_type == "humidity":
        if avg_val > 75.0:
            return {
                "clothing": ["Wear breathable, moisture-wicking synthetic fabrics or lightweight cotton to aid sweat evaporation.", "Keep a clean towel or sweatbands handy for outdoor tasks."],
                "activities": ["Reduce intensity of outdoor workouts as high humidity reduces sweat cooling efficiency.", "Prefer indoor or air-conditioned spaces if conditions feel oppressive."],
                "travel": ["Use vehicle windshield defoggers/AC to maintain clear visibility.", "Reduce speed in case of sudden fog or moisture haze on roads."],
                "custom_advice": ["Elevated mold and mildew risk. Run dehumidifiers and maximize air circulation.", "Monitor crops for fungal diseases and apply treatment if necessary."]
            }
        elif avg_val < 35.0:
            return {
                "clothing": ["Wear comfortable fabrics, apply moisturizer, and use lip balm to protect skin.", "Protect eyes with sunglasses from dry, dusty air."],
                "activities": ["Maintain high fluid intake to combat rapid dehydration.", "Avoid open burning as low humidity increases wildfire ignition risks."],
                "travel": ["Keep drinking water inside the vehicle. Keep cabin ventilation moderate.", "Exercise standard travel cautions."],
                "custom_advice": ["Elevated static electricity risk. Monitor equipment grounding.", "Increase irrigation frequency for shallow-root crops due to dry soil conditions."]
            }
        else:
            return {
                "clothing": ["Wear standard comfortable layers appropriate for current temperatures.", "Standard apparel is suitable."],
                "activities": ["Comfortable humidity levels. Enjoy normal indoor or outdoor activities.", "No humidity-related activity adjustments needed."],
                "travel": ["Standard travel conditions. Keep windows or cabin ventilation normal.", "Exercise normal travel precautions."],
                "custom_advice": ["Humidity is within normal bounds. Standard agricultural routines apply.", "No specific sector warnings are active."]
            }
    elif field_type == "precipitation":
        if avg_val > 5.0:
            return {
                "clothing": ["Wear a fully waterproof raincoat with a hood, water-resistant pants, and waterproof boots.", "Carry a heavy-duty, wind-resistant umbrella."],
                "activities": ["Postpone outdoor events and prefer indoor activities.", "Avoid low-lying pathways, hiking trails near streams, or zones prone to waterlogging."],
                "travel": ["Slippery roads and reduced visibility. Reduce speed, double following distance, and turn on headlights.", "Avoid driving through standing water or flooded underpasses under any circumstances."],
                "custom_advice": ["Flood warning: Inspect sump pumps, clear building gutters, and check site drainage.", "Ensure agricultural fields have clear drainage channels to prevent root rot."]
            }
        elif avg_val > 0.5:
            return {
                "clothing": ["Wear a water-repellent jacket or windbreaker and carry a compact umbrella.", "Wear closed-toe shoes to handle damp surfaces."],
                "activities": ["Plan outdoor activities with flexible timing; have indoor backups ready.", "Avoid slippery outdoor stairs or decks."],
                "travel": ["Roads may be slick, especially immediately after rain begins. Drive with extra care.", "Use windshield wipers and keep defoggers on low."],
                "custom_advice": ["Favorable soil moisture replenishment. Monitor local rain gauges.", "Drainage systems should be clear. No special warnings."]
            }
        else:
            return {
                "clothing": ["Standard dry-weather clothing based on temperature conditions.", "No wet-weather gear needed."],
                "activities": ["Great conditions for outdoor events, construction, and sports.", "Enjoy normal outdoor activities."],
                "travel": ["Dry road surfaces and normal visibility. Exercise standard travel precautions.", "Normal commuting conditions."],
                "custom_advice": ["Monitor soil moisture depletion in agricultural zones.", "Standard crop watering schedules apply. No specific warnings."]
            }
    else:  # wind_radiation
        if avg_val is None:
            recs = {
                "clothing": ["Standard seasonal clothing; wind speed data is unavailable for this window."],
                "activities": ["Check local wind advisories before exposed outdoor activities."],
                "travel": ["Exercise standard travel caution; wind speed data is unavailable."],
                "custom_advice": ["Wind speed data is unavailable for this forecast window."],
            }
        elif avg_val > 50.0:
            recs = {
                "clothing": ["Wear windproof outerwear, secure hats/glasses, and protect eyes from dust/debris.", "Avoid loose clothing or accessories that can catch the wind."],
                "activities": ["Stay indoors if possible. High risk of falling branches, power outages, and wind damage.", "Do not work at heights or handle large open boards/signs."],
                "travel": ["Extreme crosswinds. Hold steering wheel with both hands, reduce speed, and watch for debris on road.", "High-profile vehicles should avoid driving on bridges or open highways."],
                "custom_advice": ["High wind warning: Secure all structural installations and outdoor equipment.", "High wind generation capacity, but expect potential grid disruptions due to fallen lines."]
            }
        elif avg_val > 30.0:
            recs = {
                "clothing": ["Wear windbreaker jackets and secure any loose personal items.", "Keep sunglasses on to protect eyes from wind-blown dust."],
                "activities": ["Great for wind sports, but avoid areas directly under older trees or power lines.", "Keep outdoor dining or tent events secured."],
                "travel": ["Watch for gusty crosswinds, especially on open roads. Keep a steady grip on the wheel.", "Expect minor delays due to possible debris or branches on the roadway."],
                "custom_advice": ["Wind alert: Secure outdoor furniture, trash bins, and loose building materials.", "Wind power generation potential is high; optimize grid intake."]
            }
        else:
            solar_note = (
                "Wind loads are minimal across local structures and grids."
                if rad_avg is not None
                else "Wind loads are minimal. Standard solar power generation potential."
            )
            recs = {
                "clothing": ["Standard seasonal clothing. No special wind protection required.", "Normal apparel is suitable."],
                "activities": ["Calm conditions. Excellent for hiking, cycling, tennis, and other outdoor sports.", "Enjoy standard activities."],
                "travel": ["Calm and clear travel conditions. Exercise standard travel cautions.", "Normal commuting conditions."],
                "custom_advice": [solar_note, "No specific wind sector warnings are active."]
            }

        if rad_avg is not None:
            if rad_avg > 20.0:
                recs["clothing"].append(
                    f"High solar radiation ({rad_avg:.1f} MJ/m²): wear UV-blocking sunglasses, a wide-brimmed hat, and apply SPF 30+ sunscreen."
                )
                recs["activities"].append(
                    "Limit prolonged direct sun exposure during peak midday irradiance (11:00-15:00) and stay hydrated."
                )
                recs["travel"].append(
                    "Use sun visors and glare-reducing eyewear during bright driving conditions."
                )
                recs["custom_advice"].append(
                    f"Strong solar irradiance ({rad_avg:.1f} MJ/m²): high photovoltaic (PV) generation potential; monitor crop evapotranspiration."
                )
            elif rad_avg < 8.0:
                recs["clothing"].append(
                    f"Low solar irradiance ({rad_avg:.1f} MJ/m²): overcast or dim skies may feel cooler outdoors; bring a light extra layer."
                )
                recs["activities"].append(
                    "Lower natural daylight levels: plan visibility-sensitive outdoor activities earlier in the day."
                )
                recs["travel"].append(
                    "Use daytime running lights or headlights if overcast skies reduce road visibility."
                )
                recs["custom_advice"].append(
                    f"Low solar radiation ({rad_avg:.1f} MJ/m²): reduced solar PV output expected; plan grid backup and greenhouse supplemental lighting."
                )
            else:
                recs["clothing"].append(
                    f"Moderate solar radiation ({rad_avg:.1f} MJ/m²): sunglasses and basic sun protection are advised for extended outdoor stays."
                )
                recs["custom_advice"].append(
                    f"Moderate solar irradiance ({rad_avg:.1f} MJ/m²): steady solar PV generation and normal crop photosynthetic conditions."
                )

        return recs
