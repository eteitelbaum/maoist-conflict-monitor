// Style functions for the dash-leaflet map. Dash loads every .js file in assets/ by itself.
// In app.py, style={"variable": "satp.districtStyle"} points the GeoJSON layer here.
// Leaflet calls the function once per district, and again whenever the layer's `hideout`
// changes: the shapes stay in the browser, and a filter change sends only `hideout`.
window.satp = Object.assign({}, window.satp, {
    // hideout = {colors: {district_id: "#rrggbb"}, states: [state IDs in view] or null}
    districtStyle: function (feature, context) {
        const h = context.hideout || {};
        const p = feature.properties;
        const inView = !h.states || h.states.includes(p.pc11_state_id);
        if (!inView) {
            // districts outside the selected state: faint outline only
            return {fillOpacity: 0, color: "#cccccc", weight: 0.3, opacity: 0.6};
        }
        const color = (h.colors || {})[p.pc11_district_id] || "#eeeeee";
        return {fillColor: color, fillOpacity: 0.85, color: "#999999", weight: 0.3, opacity: 1};
    },
    // outline of the district under the mouse
    hoverStyle: function () {
        return {weight: 2, color: "#333333"};
    },
    // state borders drawn over the districts
    stateStyle: function () {
        return {fill: false, color: "#555555", weight: 1};
    },
    // incidents placed at a village or town: a dot in the actor's color, with a white ring
    pointMarker: function (feature, latlng) {
        // pane "incidents" (app.py) sits above the districts, so hovering a district can't cover the dots
        return L.circleMarker(latlng, {radius: 4, fillColor: feature.properties.color, fillOpacity: 0.9,
                                       color: "#ffffff", weight: 1, pane: "incidents"});
    },
    // DBSCAN clusters: dashed outlines in bright green, as on the Week 10 map
    clusterStyle: function () {
        return {fill: false, color: "#34c759", weight: 2.5,
                dashArray: "4 3"};
    },
});
